package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (b *batchedMetalDecoder) supportsLookup() bool { return true }

func (b *batchedMetalDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) (verified []int, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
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
		state, err := b.lookupCheckpoint.ensure(d.ops.newBuffer, d.qwen35StateFloats())
		if err != nil {
			return nil, err
		}
		if pos > 0 {
			if err := d.copyQwen35State(state, s.slot, 0, false, false); err != nil {
				return nil, err
			}
		}
		if err := b.prefillQwen35Chunk(window, s.slot, pos, rows, logits); err != nil {
			return nil, err
		}
	} else {
		var states [2 * (servingDraftTokens + 1)]uint32
		base := uint32(s.slot * d.maxLen * d.kvDim)
		for i := range window {
			states[2*i], states[2*i+1] = base, uint32(pos+i)
		}
		if err := b.forward(window, states[:2*rows], logits, nil); err != nil {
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
		if err := b.prefillQwen35Chunk(window[:len(verified)], s.slot, pos, 0, nil); err != nil {
			return nil, err
		}
	}
	s.length += len(verified)
	return verified, nil
}
