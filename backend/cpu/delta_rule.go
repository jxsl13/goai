package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/deltarule"
	"github.com/jxsl13/goai/tensor"
)

func deltaruleKernel(backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
		return deltarule.Run(ctx, in, backward, parallelWork)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpDeltaRule, dt, deltaruleKernel(false))
		std.add(backend.OpDeltaRuleBackward, dt, deltaruleKernel(true))
	}
}
