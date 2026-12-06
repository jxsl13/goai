//go:build darwin && cgo

package metal

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// ViTGraphHostBackend selects CPU execution below the measured Apple Silicon
// submission crossover for host-resident vision transformer tensors.
func (Backend) ViTGraphHostBackend(a backend.ViTLossAndGradAttrs, training bool) backend.Backend {
	if runtime.GOARCH != "arm64" || a.Batch <= 0 || a.Batch > 8 ||
		a.Dim <= 0 || a.Dim > 64 || a.Hidden <= 0 || a.Hidden > 256 ||
		a.Patches <= 0 || a.Patches > 256 || a.Depth <= 0 || a.Depth > 12 ||
		a.PatchDim <= 0 || a.PatchDim > 768 || a.Classes <= 0 || a.Classes > 1024 {
		return nil
	}
	seq := a.Patches + 1
	// Projections, both attention products, the two feed-forward products,
	// patch embedding, and the final classifier.
	block := (4*a.Dim*a.Dim+2*a.Dim*a.Hidden)*seq + 2*seq*seq*a.Dim
	work := a.Batch * (a.Depth*block + a.Patches*a.PatchDim*a.Dim + a.Dim*a.Classes)
	limit := 2_250_000
	if training {
		limit = 750_000
	}
	if work > limit {
		return nil
	}
	cpu, _ := cpuPrefers(backend.OpLayerNorm, tensor.F32)
	return cpu
}
