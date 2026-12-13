package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type deviceGuidedSampler interface {
	GuidedBase() nlp.TokenSampler
	GuidedMask() []uint32
	AcceptGuidedToken(int)
}

type maskedBatchArgmax interface {
	maskedArgmax(masks [][]uint32, indices []int32) error
}

type maskedBatchLogprobs interface {
	maskedLogprobs(masks [][]uint32, counts []int32, capacity int, ids []int32, scores []float32) error
}

func (b *batchIteration) maskedDraw(logits gpudecode.BatchLogits) ([]int32, bool, error) {
	device, ok := logits.(maskedBatchArgmax)
	if !ok {
		return nil, false, nil
	}
	rows := len(b.ready)
	b.guides = slices.Grow(b.guides[:0], rows)[:rows]
	b.scoreCounts = slices.Grow(b.scoreCounts[:0], rows)[:rows]
	defer clear(b.guides)
	scored := -1
	guided := false
	for i, r := range b.ready {
		b.scoreCounts[i] = -1
		if r.pos+1 < len(r.history) || r.ctx.Err() != nil {
			continue
		}
		b.scoreCounts[i] = int32(r.logprobs)
		scored = max(scored, r.logprobs)
		if r.sampler == nil || fastGreedySampler(r.sampler) {
			continue
		}
		guide, ok := r.sampler.(deviceGuidedSampler)
		if !ok || !fastGreedySampler(guide.GuidedBase()) {
			return nil, false, nil
		}
		b.guides[i] = guide
		guided = true
	}
	if !guided && scored < 0 {
		return nil, false, nil
	}
	b.masks = slices.Grow(b.masks[:0], rows)[:rows]
	b.maskedIDs = slices.Grow(b.maskedIDs[:0], rows)[:rows]
	defer clear(b.masks)
	for i, guide := range b.guides {
		if guide != nil {
			mask := guide.GuidedMask()
			if len(mask) != (logits.Cols()+31)/32 {
				return nil, false, nil
			}
			b.masks[i] = mask
		}
	}
	if scored >= 0 {
		device, ok := logits.(maskedBatchLogprobs)
		if !ok {
			return nil, false, nil
		}
		stride := scored + 1
		size := rows * stride
		b.scoreIDs = slices.Grow(b.scoreIDs[:0], size)[:size]
		b.scoreValues = slices.Grow(b.scoreValues[:0], size)[:size]
		if err := device.maskedLogprobs(b.masks, b.scoreCounts, scored, b.scoreIDs, b.scoreValues); err != nil {
			return nil, true, err
		}
		b.scoreStride = stride
		for i := range b.maskedIDs {
			b.maskedIDs[i] = b.scoreIDs[i*stride]
		}
	} else if err := device.maskedArgmax(b.masks, b.maskedIDs); err != nil {
		return nil, true, err
	}
	for i, guide := range b.guides {
		if guide != nil && b.maskedIDs[i] >= 0 && b.ready[i].ctx.Err() == nil {
			guide.AcceptGuidedToken(int(b.maskedIDs[i]))
		}
	}
	return b.maskedIDs, true, nil
}

func (l *metalBatchLogits) maskedArgmax(masks [][]uint32, indices []int32) error {
	device, ok := l.buf.(interface {
		MaskedArgmaxRowsInto(int, []uint32, []int32) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks masked argmax")
	}
	return device.MaskedArgmaxRowsInto(l.cols, l.packMasks(masks), indices)
}

func (l *metalBatchLogits) maskedLogprobs(masks [][]uint32, counts []int32, capacity int, ids []int32, scores []float32) error {
	device, ok := l.buf.(interface {
		MaskedLogprobsRowsInto(int, []uint32, []int32, int, []int32, []float32) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks masked logprobs")
	}
	return device.MaskedLogprobsRowsInto(l.cols, l.packMasks(masks), counts, capacity, ids, scores)
}

func (l *metalBatchLogits) packMasks(masks [][]uint32) []uint32 {
	stride := (l.cols + 31) / 32
	flat := make([]uint32, l.rows*stride)
	for i, mask := range masks {
		row := flat[i*stride:][:stride]
		if mask == nil {
			for j := range row {
				row[j] = ^uint32(0)
			}
		} else {
			copy(row, mask)
		}
	}
	return flat
}

func batchHostLogprobs(row []float32, mask []uint32, token, count int) []TokenLogprob {
	allowed := func(i int) bool {
		return mask == nil || mask[i/32]&(uint32(1)<<(i%32)) != 0
	}
	peak := math.Inf(-1)
	var ranked [20]int
	top := ranked[:0]
	for id, v := range row {
		if !allowed(id) || math.IsNaN(float64(v)) {
			continue
		}
		peak = max(peak, float64(v))
		i := len(top)
		for i > 0 && v > row[top[i-1]] {
			i--
		}
		if i >= count {
			continue
		}
		top = ranked[:min(len(top)+1, count)]
		copy(top[i+1:], top[i:])
		top[i] = id
	}
	total := 0.0
	if !math.IsInf(peak, 0) {
		for id, v := range row {
			if allowed(id) && !math.IsNaN(float64(v)) {
				total += math.Exp(float64(v) - peak)
			}
		}
	}
	logMass := math.Log(total)
	logprob := func(id int) TokenLogprob {
		value := math.Inf(-1)
		if total > 0 && uint(id) < uint(len(row)) && allowed(id) && !math.IsNaN(float64(row[id])) {
			value = (float64(row[id]) - peak) - logMass
		}
		return TokenLogprob{ID: id, Logprob: float32(value)}
	}
	out := make([]TokenLogprob, 1, len(top)+1)
	out[0] = logprob(token)
	for _, id := range top {
		out = append(out, logprob(id))
	}
	return out
}
