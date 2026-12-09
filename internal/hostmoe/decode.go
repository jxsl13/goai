package hostmoe

import (
	"cmp"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// GateScores converts a single row of F32 router logits to the precision used
// by top-k gating. The returned slice uses scratch when it has room.
func GateScores(logits *tensor.Tensor, scratch []float64) []float64 {
	n := logits.Shape()[1]
	if cap(scratch) < n {
		scratch = make([]float64, n)
	}
	scores := scratch[:n]
	for i, v := range logits.Contiguous().Storage().F32()[:n] {
		scores[i] = float64(v)
	}
	return scores
}

type decodeExpert struct {
	id     int
	weight float64
	output *tensor.Tensor
	err    error
}

// DecodeRow projects the selected experts for one eager host row and combines
// their F32 results in ascending expert order. Each projection must return a
// privately owned output of the same width. The first output holds the mixture.
func DecodeRow(x *tensor.Tensor, selected []int, weights []float64, concurrent bool, project Project) (*tensor.Tensor, error) {
	work := make([]decodeExpert, len(selected))
	for j, i := range selected {
		work[j] = decodeExpert{id: i, weight: weights[j]}
	}
	slices.SortFunc(work, func(a, b decodeExpert) int { return cmp.Compare(a.id, b.id) })
	eval := func(lo, hi int) {
		for j := lo; j < hi; j++ {
			ex := &work[j]
			ex.output, ex.err = project(ex.id, x)
		}
	}
	if concurrent && len(work) > 1 && x.Shape()[1] >= 256 {
		parallel.Rows(len(work), eval)
	} else {
		eval(0, len(work))
	}
	for i := range work {
		if work[i].err != nil {
			return nil, work[i].err
		}
	}
	return combineDecodeExperts(work), nil
}

func combineDecodeExperts(work []decodeExpert) *tensor.Tensor {
	out := work[0].output.Contiguous()
	dst := out.Storage().F32()[:out.Numel()]
	// Assign the first product directly, preserving signed zero in top-1 routing.
	w := float32(work[0].weight)
	for j := range dst {
		dst[j] *= w
	}
	for _, e := range work[1:] {
		w := float32(e.weight)
		for j, v := range e.output.Contiguous().Storage().F32()[:len(dst)] {
			dst[j] += float32(v * w)
		}
	}
	return out
}
