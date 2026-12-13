package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (b *batchedMetalDecoder) mixedBatchLimit() int {
	if b.model == nil || b.model.qwen35 != nil {
		return 0
	}
	return metalBatchTile
}

// mixedStep records one dense forward for both prompt chunks and decoding
// tokens. The first decodeRows sequences each supply one token and produce logits.
func (b *batchedMetalDecoder) mixedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if decodeRows <= 0 || decodeRows >= len(active) || b.mixedBatchLimit() == 0 {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch")
	}
	if err := b.selectSequences(active, len(groups)); err != nil {
		return nil, nil, err
	}
	d := b.model
	tokens := make([]int, 0, metalBatchTile)
	states := make([]uint32, 0, metalBatchTile*2)
	selected := make([]int, decodeRows)
	for i, group := range groups {
		seq := b.active[i]
		if len(group) == 0 || len(group) > d.maxLen-seq.length ||
			len(group) > metalBatchTile-len(tokens) || (i < decodeRows && len(group) != 1) {
			return nil, nil, fmt.Errorf("nlp/gpu: invalid mixed Metal batch length at row %d", i)
		}
		if i < decodeRows {
			selected[i] = len(tokens)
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
	if b.paged != nil {
		if err := b.reservePaged(len(groups)); err != nil {
			return nil, nil, err
		}
	}
	var logits buffer
	var err error
	if greedy {
		logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, decodeRows, d.v)
	} else {
		logits, err = d.ops.scratchBuffer(decodeRows * d.v)
	}
	if err != nil {
		return nil, nil, err
	}
	if err := b.forward(tokens, states, logits, selected, nil, nil); err != nil {
		if !greedy {
			logits.Release()
		}
		return nil, nil, err
	}
	if greedy {
		next := make([]int32, decodeRows)
		if err := batchArgmax(logits, d.v, next); err != nil {
			return nil, nil, err
		}
		b.advanceMixed(groups)
		return next, nil, nil
	}
	b.advanceMixed(groups)
	return nil, &metalBatchLogits{buf: logits, rows: decodeRows, cols: d.v}, nil
}

func (b *batchedMetalDecoder) advanceMixed(groups [][]int32) {
	for i, group := range groups {
		b.active[i].length += len(group)
	}
}
