package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (*batchedMetalDecoder) supportsLookup() bool { return true }

func (b *batchedMetalDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) (verified []int, err error) {
	if b.paged != nil {
		tokens, err := b.verifyLookupBatch([]gpudecode.BatchSequence{seq}, [][]int{window})
		if err != nil {
			return nil, err
		}
		return tokens[0], nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.dropNextDecode()
	var active [1]gpudecode.BatchSequence
	active[0] = seq
	if err := b.selectSequences(active[:], 1); err != nil {
		return nil, err
	}
	d, s := b.model, b.active[0]
	rows, pos := len(window), s.length
	if rows < 2 || rows > servingDraftTokens+1 || rows > d.maxLen-pos {
		return nil, fmt.Errorf("nlp/gpu: invalid Metal speculative window length %d", rows)
	}
	for _, token := range window {
		if uint(token) >= uint(d.v) {
			return nil, fmt.Errorf("nlp/gpu: Metal speculative token %d outside vocabulary", token)
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			b.invalidateRecurrent(1)
		}
	}()

	if d.qwen35 != nil {
		state, err := b.reserveLookupCheckpoint(d.qwen35StateFloats())
		if err != nil {
			return nil, err
		}
		if pos > 0 {
			if err := d.copyQwen35State(state, s.slot, 0, false, false); err != nil {
				return nil, err
			}
		}
		if err := b.prefillQwen35Chunk(window, s.slot, pos, rows, logits, nil); err != nil {
			return nil, err
		}
	} else {
		var states [2 * (servingDraftTokens + 1)]uint32
		base := uint32(s.slot * d.maxLen * d.kvDim)
		for i := range window {
			states[2*i], states[2*i+1] = base, uint32(pos+i)
		}
		if err := b.forward(window, states[:2*rows], logits, nil, nil, nil); err != nil {
			return nil, err
		}
	}

	var indices [servingDraftTokens + 1]int32
	if err := batchArgmax(logits, d.v, indices[:rows]); err != nil {
		return nil, err
	}
	verified = acceptLookupRows(b.lookupAccepted[:0], window, indices[:rows])
	b.lookupAccepted = verified
	if d.qwen35 != nil && len(verified) < rows {
		if pos > 0 {
			if err := d.copyQwen35State(b.lookupCheckpoint.b, s.slot, 0, false, true); err != nil {
				return nil, err
			}
		}
		if err := b.prefillQwen35Chunk(window[:len(verified)], s.slot, pos, 0, nil, nil); err != nil {
			return nil, err
		}
	}
	s.length += len(verified)
	return verified, nil
}

// A grouped verification step keeps the token rows of each slot contiguous.
type metalTokenSpan struct {
	start, rows int
	slot, pos   int
}

type metalLookupBatch struct {
	tokens       [batchedLookupRows]int
	states       [2 * batchedLookupRows]uint32
	spans        [batchedLookupRows]metalTokenSpan
	rows, groups int
}

func (v *metalLookupBatch) append(s *metalBatchSequence, window []int, base uint32) {
	start := v.rows
	v.rows += len(window)
	copy(v.tokens[start:v.rows], window)
	for i := range window {
		row := start + i
		v.states[2*row], v.states[2*row+1] = base, uint32(s.length+i)
	}
	v.spans[v.groups] = metalTokenSpan{start: start, rows: len(window), slot: s.slot, pos: s.length}
	v.groups++
}

func (b *batchedMetalDecoder) lookupBatchCapacity() int {
	if b.model.qwen35 == nil {
		return batchedLookupRows
	}
	if stride := b.model.qwen35StateFloats(); stride > 0 {
		return metalPrefixCheckpointBytes / (4 * stride)
	}
	return batchedLookupRows
}

func (b *batchedMetalDecoder) reserveLookupCheckpoint(floats int) (buffer, error) {
	if floats == 0 {
		return nil, nil
	}
	if b.lookupCheckpoint.n < floats {
		b.lookupCheckpoint.release()
		buf, err := b.model.ops.scratchBuffer(floats)
		if err != nil {
			return nil, err
		}
		b.lookupCheckpoint = growBuffer{b: buf, n: floats}
	}
	return b.lookupCheckpoint.b, nil
}

// verifyLookupBatch executes one forward for the ordinary and proposed rows.
// Only rejected recurrent slots are restored and replayed.
func (b *batchedMetalDecoder) verifyLookupBatch(active []gpudecode.BatchSequence, windows [][]int) (_ [][]int, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.verifyWindows(active, windows, nil)
}

func (b *batchedMetalDecoder) verifyWindows(active []gpudecode.BatchSequence, windows [][]int, capture buffer) (_ [][]int, err error) {
	b.dropNextDecode()
	if err := b.selectSequences(active, len(windows)); err != nil {
		return nil, err
	}
	d := b.model
	var batch metalLookupBatch
	var snapshots [batchedLookupRows]int
	count := 0
	for i, window := range windows {
		if len(window) == 0 || len(window) > servingDraftTokens+1 || len(window) > d.maxLen-b.active[i].length ||
			len(window) > batchedLookupRows-batch.rows {
			return nil, fmt.Errorf("nlp/gpu: invalid grouped Metal speculative window at row %d", i)
		}
		for _, token := range window {
			if uint(token) >= uint(d.v) {
				return nil, fmt.Errorf("nlp/gpu: Metal speculative token %d outside vocabulary", token)
			}
		}
		batch.append(b.active[i], window, b.cacheBase(b.active[i]))
		snapshots[i] = -1
		if len(window) > 1 && d.qwen35 != nil && b.active[i].length > 0 {
			snapshots[i] = count
			count++
		}
	}
	if b.paged != nil {
		for i, seq := range b.active[:len(active)] {
			b.paged.ends[i] = seq.length + len(windows[i])
		}
		if err := b.reservePaged(len(active)); err != nil {
			return nil, err
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, batch.rows, d.v)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			b.invalidateRecurrent(len(active))
		}
	}()
	if count > 0 {
		if count > b.lookupBatchCapacity() {
			return nil, fmt.Errorf("nlp/gpu: grouped Metal checkpoint budget exceeded")
		}
		state, err := b.reserveLookupCheckpoint(count * d.qwen35StateFloats())
		if err != nil {
			return nil, err
		}
		if err := b.copyLookupCheckpoints(state, snapshots[:len(active)], false); err != nil {
			return nil, err
		}
	}
	if err := b.forwardLookupBatch(&batch, logits, capture); err != nil {
		return nil, err
	}
	var indices [batchedLookupRows]int32
	if err := batchArgmax(logits, d.v, indices[:batch.rows]); err != nil {
		return nil, err
	}
	b.lookupAccepted = slices.Grow(b.lookupAccepted[:0], batch.rows)
	var verified [batchedLookupRows][]int
	var replay metalLookupBatch
	restore := false
	for i, window := range windows {
		span := batch.spans[i]
		start := len(b.lookupAccepted)
		b.lookupAccepted = acceptLookupRows(b.lookupAccepted, window, indices[span.start:span.start+span.rows])
		verified[i] = b.lookupAccepted[start:]
		if d.qwen35 != nil && len(verified[i]) < span.rows {
			replay.append(b.active[i], window[:len(verified[i])], b.cacheBase(b.active[i]))
			restore = restore || snapshots[i] >= 0
		} else {
			snapshots[i] = -1
		}
	}
	if restore {
		if err := b.copyLookupCheckpoints(b.lookupCheckpoint.b, snapshots[:len(active)], true); err != nil {
			return nil, err
		}
	}
	if replay.rows > 0 {
		if err := b.forwardLookupBatch(&replay, nil, nil); err != nil {
			return nil, err
		}
	}
	for i, seq := range b.active[:len(active)] {
		seq.length += len(verified[i])
		if b.paged != nil {
			b.paged.trim(seq.slot, metalKVPages(seq.length))
		}
	}
	return verified[:len(active)], nil
}

func (b *batchedMetalDecoder) forwardLookupBatch(batch *metalLookupBatch, logits, capture buffer) error {
	if b.paged == nil && batch.groups == 1 && b.model.qwen35 != nil {
		span := batch.spans[0]
		logitRows := batch.rows
		if logits == nil {
			logitRows = 0
		}
		return b.prefillQwen35Chunk(batch.tokens[:batch.rows], span.slot, span.pos, logitRows, logits, capture)
	}
	return b.forward(batch.tokens[:batch.rows], batch.states[:2*batch.rows], logits, nil, batch.spans[:batch.groups], capture)
}

func (b *batchedMetalDecoder) copyLookupCheckpoints(data buffer, snapshots []int, restore bool) error {
	if data == nil {
		return nil
	}
	d := b.model
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	stride := d.qwen35StateFloats()
	for i, index := range snapshots {
		if index >= 0 {
			if err := d.recordQwen35StateCopy(r, data, index*stride, b.active[i].slot, 0, false, restore); err != nil {
				return err
			}
		}
	}
	return r.Finish()
}
