package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

const qwenMixedRows = 32

// promptProbeOrder proposes a mixed width and which standalone tile
// to measure first. The default budget often fits only one tile.
// On M2 Pro, 56 grouped rows amortize expert reads with more headroom
// under the default 200 ms stall budget than 64 rows.
func (b *batchedMetalDecoder) promptProbeOrder() (mixedRows int, wideFirst bool) {
	const rows = 56
	if b.paged != nil && b.mtp == nil && b.model != nil && b.model.groupsMLX4Prompt(rows) {
		return rows, true
	}
	return 0, false
}

// Keep prompt and decode rows in one projection when they fit. For long
// prompts, only trade extra iterations for a cheaper shared projection
// at widths where this improves throughput.
func (b *batchedMetalDecoder) mixedPromptRows(decodeRows, limit, pending int) int {
	// Dense batches can use complete projection tiles when the active
	// decodes count toward the tile. Short batches use pairs of eight
	// rows. Keep at least seven eighths of the prompt allowance and
	// avoid splitting a prompt that would otherwise finish this pass.
	tile := b.denseTile
	// Mapped Qwen3 pays for a fifth eight-row tile if the default
	// prompt chunk is full before counting the active streams.
	if limit == qwenMixedRows && b.qwen3PromptPeers() {
		tile = qwenMixedRows
	}
	if tile > 0 && limit >= 32 && limit < 2*tile {
		tile = 16
	}
	if tile > 0 && limit <= metalBatchTile && limit%tile == 0 && decodeRows > 0 && decodeRows < tile && decodeRows <= limit/8 {
		aligned := limit - decodeRows
		if pending <= aligned || pending > limit {
			return aligned
		}
	}
	if limit <= 0 || limit > qwenMixedRows || !b.canMix(decodeRows, qwenMixedRows) || b.model.qwen35 == nil {
		return limit
	}
	// With two active decode tiles, keep short appends within one
	// additional tile. Wider passes still pay off for long prompts.
	if decodeRows > 8 && b.shortPrefillTile >= 48 && pending <= limit {
		return min(limit, 24-decodeRows)
	}
	shared := min(limit, qwenMixedRows-decodeRows)
	maxDecode := 4
	if b.shortPrefillTile >= qwenMixedRows {
		// Mapped Q4_K on M2 Pro benefits through eight decode rows.
		maxDecode = 8
	}
	if decodeRows > maxDecode && pending > limit {
		// Compare ceiling divisions without adding to the prompt length.
		if (pending-1)/shared > (pending-1)/limit {
			return limit
		}
	}
	return shared
}

func (b *batchedMetalDecoder) canMix(decodeRows, total int) bool {
	if b.model == nil || decodeRows < 1 || total <= decodeRows {
		return false
	}
	if b.model.qwen35 == nil {
		return total <= metalBatchTile
	}
	if b.paged == nil || b.mtp != nil || b.model.moe || decodeRows > 16 {
		return false
	}
	// The compact mapped projection can keep a full prompt chunk
	// alongside 9–16 decoding rows in one six-tile pass.
	if decodeRows > 8 && b.shortPrefillTile >= 48 {
		return total <= 48
	}
	return total <= qwenMixedRows
}

// mixedStep records one forward for both prompt chunks and decoding
// tokens. The first decodeRows sequences each supply one token and produce logits.
func (b *batchedMetalDecoder) mixedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error) {
	if decodeRows <= 0 {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch")
	}
	return b.selectedStep(active, groups, decodeRows, greedy, nil)
}

// With no leading decode rows each prompt contributes its final row.
func (b *batchedMetalDecoder) selectedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool, replay [][]int) ([]int32, gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if decodeRows < 0 || decodeRows >= len(active) || replay != nil && (b.paged == nil || decodeRows != 0 || len(replay) != len(groups)) {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch")
	}
	if err := b.selectSequences(active, len(groups)); err != nil {
		return nil, nil, err
	}
	d := b.model
	tokens, states := b.promptInputs(metalBatchTile)
	outputs := decodeRows
	if outputs == 0 {
		outputs = len(active)
		b.dropNextDecode()
	}
	selected := make([]int, outputs)
	var spans []metalTokenSpan
	if d.qwen35 != nil {
		spans = make([]metalTokenSpan, 0, len(groups)-decodeRows)
	}
	for i, group := range groups {
		seq := b.active[i]
		if replay != nil {
			// Only a leading live token has no prompt state to save.
			live := b.mlx4PromptPeers && i == 0 && len(groups) == 2 && len(group) == 1 && seq.length > 0 && replay[i] == nil
			if !live && (len(group) < 2 || len(replay[i]) != seq.length+len(group)-1) {
				return nil, nil, fmt.Errorf("nlp/gpu: invalid prompt replay at row %d", i)
			}
		}
		if len(group) == 0 || len(group) > d.maxLen-seq.length ||
			len(group) > metalBatchTile-len(tokens) || (i < decodeRows && len(group) != 1) {
			return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch length at row %d", i)
		}
		if decodeRows == 0 {
			selected[i] = len(tokens) + len(group) - 1
		}
		if i < decodeRows {
			selected[i] = len(tokens)
		} else if d.qwen35 != nil {
			spans = append(spans, metalTokenSpan{start: len(tokens), rows: len(group), slot: seq.slot, pos: seq.length})
		}
		base := b.cacheBase(seq)
		if b.paged != nil {
			b.paged.ends[i] = seq.length + len(group)
		}
		for j, token := range group {
			if !b.validInput(seq, token, seq.length+j) {
				return nil, nil, fmt.Errorf("nlp/gpu: mixed Metal batch token outside vocabulary at row %d", i)
			}
			tokens = append(tokens, int(token))
			states = append(states, base, uint32(seq.length+j))
		}
	}
	if decodeRows > 0 && !b.canMix(decodeRows, len(tokens)) {
		return nil, nil, fmt.Errorf("nlp/gpu: unsupported mixed batch shape")
	}
	if b.paged != nil {
		if err := b.reservePaged(len(groups)); err != nil {
			return nil, nil, err
		}
	}
	var logits buffer
	var owned *metalBatchLogits
	var err error
	if greedy {
		logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, outputs, d.v)
	} else {
		owned, err = b.takeLogits(outputs)
		if err == nil {
			logits = owned.buf
		}
	}
	if err != nil {
		return nil, nil, err
	}
	if replay != nil && b.prefixes != nil {
		b.prepareBatchReplays(spans)
	}
	if err := b.forward(tokens, states, logits, selected, spans, nil); err != nil {
		b.invalidateRecurrent(len(groups))
		if !greedy {
			logits.Release()
		}
		return nil, nil, err
	}
	for i, span := range spans {
		if span.replay != nil && span.replay.data == nil {
			b.publishIdleReplay(span.slot, span.replay.idleSlot, replay[i])
		} else if span.replay != nil {
			// Transfer ownership to the shared page for an aligned replay,
			// or back to this slot for a private tail.
			slot := &b.prefixes[span.slot]
			state := slot.state
			slot.state = growBuffer{}
			b.publishReplay(b.active[i], replay[i], state, promptCheckpoint)
		}
	}
	if greedy {
		next := make([]int32, outputs)
		if err := batchArgmax(logits, d.v, next); err != nil {
			b.invalidateRecurrent(len(groups))
			return nil, nil, err
		}
		b.advanceMixed(groups)
		return next, nil, nil
	}
	b.advanceMixed(groups)
	return nil, owned, nil
}

func (b *batchedMetalDecoder) advanceMixed(groups [][]int32) {
	for i, group := range groups {
		b.active[i].length += len(group)
	}
}

// A short extension may arrive before the rest of its burst. First try
// to fit the batch without recycling another client's private snapshot.
// The trial only records destinations. A failed trial changes no slots.
func (b *batchedMetalDecoder) planBatchReplays(spans []metalTokenSpan, warmOnly bool) bool {
	for i, span := range spans {
		spans[i].replay = nil
		seq := b.active[i]
		if span.rows == 1 || seq.slotOnlyCache() || seq.maxSnapshots < 0 {
			continue
		}
		if state := b.prefixes[span.slot].state.b; state != nil {
			spans[i].replay = &qwen35Replay{data: state, rows: span.rows - 1}
			continue
		}
		// A leading live token never reserves an idle slot. Try the
		// incoming replay there before recycling a saved prompt.
		reserved := spans[:i]
		if i == 1 && spans[0].rows == 1 {
			reserved = nil
		} else if warmOnly && span.pos == 0 {
			return false
		}
		if target := seq.idleReplaySlot(span.pos+span.rows-1, reserved); target >= 0 {
			spans[i].replay = &qwen35Replay{idleSlot: target, rows: span.rows - 1}
		} else if warmOnly {
			return false
		}
	}
	return true
}

func (b *batchedMetalDecoder) prepareBatchReplays(spans []metalTokenSpan) {
	if !b.planBatchReplays(spans, true) {
		// Rebuild the plan after all allocations. The last allocation
		// may recycle the first buffer or occupy an idle destination.
		for i := range spans {
			seq := b.active[i]
			if spans[i].rows == 1 || seq.slotOnlyCache() || seq.maxSnapshots < 0 {
				continue
			}
			p := &b.prefixes[seq.slot]
			p.prompt, p.promptMTP = nil, false
			if p.state.b == nil {
				p.state = seq.promptState()
			}
		}
		b.planBatchReplays(spans, false)
	}
	for _, span := range spans {
		if span.replay == nil {
			continue
		}
		if span.replay.data != nil {
			p := &b.prefixes[span.slot]
			p.prompt, p.promptMTP = nil, false
			continue
		}
		target := span.replay.idleSlot
		b.dropSlotPrefix(target)
		b.paged.trim(target, 0)
	}
}
