//go:build cgo && goexperiment.simd

package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CanParallelMatMulGrad reports whether the built-in Accelerate path can run
// the two independent F32 matmul gradients concurrently on the M2 Pro.
func (cpu *Backend) CanParallelMatMulGrad(ctx *backend.Context, a, b, cotangent *tensor.Tensor) bool {
	if !m2CheckpointAMXPhysical || gemmF32Accel == nil || runtime.GOMAXPROCS(0) < 8 ||
		cpu != std || ctx == nil || ctx.Backend != cpu || ctx.Recorder != nil ||
		a == nil || b == nil || cotangent == nil ||
		a.Dtype() != tensor.F32 || b.Dtype() != tensor.F32 || cotangent.Dtype() != tensor.F32 ||
		a.Ndim() != 2 || b.Ndim() != 2 || cotangent.Ndim() != 2 {
		return false
	}
	m, k, n := a.Shape()[0], a.Shape()[1], b.Shape()[1]
	if min(m, k, n) < 128 || max(m, k, n) > 4096 ||
		b.Shape()[0] != k || cotangent.Shape()[0] != m || cotangent.Shape()[1] != n {
		return false
	}
	// The range covers the projection, feed-forward and output GEMMs on
	// which concurrent Accelerate calls were tested.
	work := int64(m) * int64(k) * int64(n)
	return work >= 1<<25 && work <= 1<<29
}
