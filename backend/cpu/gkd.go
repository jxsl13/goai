package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/gkd"
	"github.com/jxsl13/goai/tensor"
)

func gkdKernel(backward bool) backend.Kernel {
	k := gkd.Kernel{Parallel: parallel}
	if vexpF32Fast {
		k.Log32 = vlogF32
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		a, _ := attrs.(backend.GKDAttrs)
		return k.Run(ctx, in, a, backward)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpGKD, dt, gkdKernel(false))
		std.add(backend.OpGKDBackward, dt, gkdKernel(true))
	}
}
