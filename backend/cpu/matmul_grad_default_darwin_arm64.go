//go:build !cgo || !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CanParallelMatMulGrad reports whether two independent AMX gradient
// products can run concurrently in the default CPU build.
func (cpu *Backend) CanParallelMatMulGrad(ctx *backend.Context, a, b, cotangent *tensor.Tensor) bool {
	if !f32NativeKernels && a != nil && a.Dtype() == tensor.F32 {
		return cpu.canParallelMatMulGradAMX(ctx, a, b, cotangent, tensor.F32)
	}
	return cpu.canParallelMatMulGradAMX(ctx, a, b, cotangent, tensor.F64)
}
