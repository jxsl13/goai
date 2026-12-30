package ref

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/tokenlogprobs"
	"github.com/jxsl13/goai/tensor"
)

func tokenLogProbsKernel(backward bool) backend.Kernel {
	k := tokenlogprobs.Kernel{}
	return func(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
		return k.Run(ctx, in, backward)
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpTokenLogProbs, dt, tokenLogProbsKernel(false))
		std.add(backend.OpTokenLogProbsBackward, dt, tokenLogProbsKernel(true))
	}
}
