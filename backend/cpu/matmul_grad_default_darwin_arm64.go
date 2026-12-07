//go:build !cgo || !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CanParallelMatMulGrad reports whether two independent float64 AMX gradient
// products can run concurrently in the default CPU build.
func (cpu *Backend) CanParallelMatMulGrad(ctx *backend.Context, a, b, cotangent *tensor.Tensor) bool {
	return cpu.canParallelMatMulGradF64(ctx, a, b, cotangent)
}
