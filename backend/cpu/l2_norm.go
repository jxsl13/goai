package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/l2norm"
	"github.com/jxsl13/goai/tensor"
)

func l2normKernel(backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		a, _ := attrs.(backend.L2NormalizeAttrs)
		return l2norm.Run(ctx, in, a.Eps, backward, parallelWork)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpL2Normalize, dt, l2normKernel(false))
		std.add(backend.OpL2NormalizeBackward, dt, l2normKernel(true))
	}
}
