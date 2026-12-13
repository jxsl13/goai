package gpu

import (
	"fmt"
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

func (b *batchIteration) maskedDraw(logits gpudecode.BatchLogits) ([]int32, bool, error) {
	device, ok := logits.(maskedBatchArgmax)
	if !ok {
		return nil, false, nil
	}
	rows := len(b.ready)
	b.guides = slices.Grow(b.guides[:0], rows)[:rows]
	defer clear(b.guides)
	used := false
	for i, r := range b.ready {
		if r.pos+1 < len(r.history) || r.sampler == nil || fastGreedySampler(r.sampler) || r.ctx.Err() != nil {
			continue
		}
		guide, ok := r.sampler.(deviceGuidedSampler)
		if !ok || !fastGreedySampler(guide.GuidedBase()) {
			return nil, false, nil
		}
		b.guides[i] = guide
		used = true
	}
	if !used {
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
	if err := device.maskedArgmax(b.masks, b.maskedIDs); err != nil {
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
	return device.MaskedArgmaxRowsInto(l.cols, flat, indices)
}
