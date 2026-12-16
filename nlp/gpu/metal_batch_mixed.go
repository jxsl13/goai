package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

const qwenMixedRows = 32

// Short tails share a four-tile projection with active decodes.
// For longer prompts, reserving up to four of the 32 rows for decode
// saves a separate forward pass without crowding out prompt work.
func (b *batchedMetalDecoder) mixedPromptRows(decodeRows, limit, pending int) int {
	if pending > limit && decodeRows > 4 {
		return limit
	}
	if limit <= qwenMixedRows && b.canMix(decodeRows, qwenMixedRows) && b.model.qwen35 != nil {
		return min(limit, qwenMixedRows-decodeRows)
	}
	return limit
}

func (b *batchedMetalDecoder) canMix(decodeRows, total int) bool {
	if b.model == nil || decodeRows < 1 || total <= decodeRows {
		return false
	}
	if b.model.qwen35 == nil {
		return total <= metalBatchTile
	}
	// Paged Qwen can share projections across independent decode rows
	// and contiguous prompt spans. Three-tile batches and batches above
	// four tiles often cost more than separate prompt and decode steps.
	if b.paged == nil || b.mtp != nil || b.model.moe || decodeRows > 16 {
		return false
	}
	return total <= 16 || total > 24 && total <= qwenMixedRows
}

// mixedStep records one forward for both prompt chunks and decoding
// tokens. The first decodeRows sequences each supply one token and produce logits.
func (b *batchedMetalDecoder) mixedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if decodeRows <= 0 || decodeRows >= len(active) {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch")
	}
	if err := b.selectSequences(active, len(groups)); err != nil {
		return nil, nil, err
	}
	d := b.model
	tokens := make([]int, 0, metalBatchTile)
	states := make([]uint32, 0, metalBatchTile*2)
	selected := make([]int, decodeRows)
	var spans []metalTokenSpan
	if d.qwen35 != nil {
		spans = make([]metalTokenSpan, 0, len(groups)-decodeRows)
	}
	for i, group := range groups {
		seq := b.active[i]
		if len(group) == 0 || len(group) > d.maxLen-seq.length ||
			len(group) > metalBatchTile-len(tokens) || (i < decodeRows && len(group) != 1) {
			return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch length at row %d", i)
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
			if token < 0 || int(token) >= d.v {
				return nil, nil, fmt.Errorf("nlp/gpu: mixed Metal batch token outside vocabulary at row %d", i)
			}
			tokens = append(tokens, int(token))
			states = append(states, base, uint32(seq.length+j))
		}
	}
	if !b.canMix(decodeRows, len(tokens)) {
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
		logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, decodeRows, d.v)
	} else {
		owned, err = b.takeLogits(decodeRows)
		if err == nil {
			logits = owned.buf
		}
	}
	if err != nil {
		return nil, nil, err
	}
	if err := b.forward(tokens, states, logits, selected, spans, nil); err != nil {
		b.invalidateRecurrent(len(groups))
		if !greedy {
			logits.Release()
		}
		return nil, nil, err
	}
	if greedy {
		next := make([]int32, decodeRows)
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
