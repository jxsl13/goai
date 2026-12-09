package nn

import (
	"cmp"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Convert the host router's single F32 row to the precision used by top-k gating.
func (m *SparseMoE) decodeHostGates(logits *tensor.Tensor) ([]int, []float64) {
	row := logits.Contiguous()
	n := row.Shape()[1]
	var small [256]float64
	var scores []float64
	if n <= len(small) {
		scores = small[:n]
	} else {
		scores = make([]float64, n)
	}
	for i, v := range row.Storage().F32()[:n] {
		scores[i] = float64(v)
	}
	return m.decodeGates(scores)
}

// Keep the operator path for heterogeneous output widths and bandwidth-sensitive schedules.
func (m *SparseMoE) canDecodeHostRow(ctx *backend.Context, selected []int) bool {
	// When four or more large row-major experts compete for the same CPU workers,
	// the established operator path gives steadier single-token latency.
	workers := min(parallel.Workers(), runtime.GOMAXPROCS(0))
	limited := ctx.Backend.Name() == backend.CPU && len(selected) >= 4 && workers <= 3*len(selected)
	width := -1
	for _, i := range selected {
		if i >= len(m.Experts) || m.Experts[i] == nil {
			return false
		}
		ex := m.Experts[i]
		if ex.Wgate == nil || ex.Wup == nil || ex.Wdown == nil ||
			ex.Wgate.Ndim() != 2 || ex.Wup.Ndim() != 2 ||
			ex.Wdown.Ndim() != 2 || ex.Wdown.Dtype() != tensor.F32 {
			return false
		}
		// The gate alone streams at least 1 MiB of F32 coefficients.
		if limited && ex.Wgate.Numel() >= 1<<18 && ex.Wgate.IsContiguous() &&
			ex.Wup.IsContiguous() && ex.Wdown.IsContiguous() {
			return false
		}
		n := ex.Wdown.Shape()[1]
		if width >= 0 && width != n {
			return false
		}
		width = n
	}
	// Keep pending expert outputs within the eager prefill buffer budget.
	return len(selected) == 1 || width == 0 || len(selected) <= (1<<20)/width
}

type decodeExpert struct {
	id     int
	weight float64
	output *tensor.Tensor
	err    error
}

func (m *SparseMoE) decodeHostRow(ctx *backend.Context, x *tensor.Tensor, selected []int, weights []float64) (*tensor.Tensor, error) {
	work := make([]decodeExpert, len(selected))
	for j, i := range selected {
		work[j] = decodeExpert{id: i, weight: weights[j]}
	}
	slices.SortFunc(work, func(a, b decodeExpert) int { return cmp.Compare(a.id, b.id) })
	fuser, _ := ctx.Backend.(backend.SwiGLUInPlaceFuser)
	eval := func(lo, hi int) {
		for j := lo; j < hi; j++ {
			ex := &work[j]
			ex.output, ex.err = m.Experts[ex.id].forward(ctx, x, false, fuser)
		}
	}
	if len(work) > 1 && x.Shape()[1] >= 256 {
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

// Each expert owns its final projection, so the first output can hold the mixture.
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
