package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/gla"
	"github.com/jxsl13/goai/tensor"
)

func glaKernel(backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
		return gla.Run(ctx, in, backward, parallelWork)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpGLA, dt, glaKernel(false))
		std.add(backend.OpGLABackward, dt, glaKernel(true))
	}
}
