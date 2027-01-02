package ref

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/halfattn"
	"github.com/jxsl13/goai/tensor"
)

// Accumulate every contribution from shared heads before narrowing gradients.
func halfMHA(kernel backend.Kernel, backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		a, err := halfattn.Validate(in, attrs, backward)
		if err != nil {
			return nil, err
		}
		wide := make([]*tensor.Tensor, len(in))
		for i, t := range in {
			wide[i] = t.Cast(tensor.F64)
		}
		out, err := kernel(ctx, wide, a)
		if err != nil {
			return nil, err
		}
		for i, t := range out {
			out[i] = t.Cast(in[0].Dtype())
		}
		return out, nil
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		std.add(backend.OpMHA, dt, halfMHA(mhaKernel, false))
		std.add(backend.OpMHABackward, dt, halfMHA(mhaBackwardKernel, true))
	}
}
