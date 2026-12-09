package nn

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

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
