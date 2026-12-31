package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

func policyKernel(op backend.Op) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		var eps, beta float64
		count := 3
		if op == backend.OpGRPO {
			a, _ := attrs.(backend.GRPOAttrs)
			a = a.WithDefaults()
			eps, beta = a.Epsilon, a.Beta
			count = 4
		} else {
			a, _ := attrs.(backend.PPOClipAttrs)
			eps = a.WithDefaults().Epsilon
		}
		if len(in) == count {
			if value, ok := policyclip.Loss(in, eps, beta); ok {
				out := tensor.NewOn(ctx.Device(), in[0].Dtype(), tensor.Shape{})
				out.SetF64(value)
				return []*tensor.Tensor{out}, nil
			}
		}
		return backend.Execute(backend.NewContext().WithBackend(backend.Reference()), op, in, attrs)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpGRPO, dt, policyKernel(backend.OpGRPO))
		std.add(backend.OpPPOClip, dt, policyKernel(backend.OpPPOClip))
	}
}
