package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	RegisterVJP(backend.OpTiedProjection, func(ctx *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return tiedGrad(ctx, in, g, true, true)
	})
}

// Y = X Wᵀ. Computing dW = dYᵀ X directly avoids a vocabulary-sized
// intermediate and its transpose. dX reads W in its original layout.
func tiedGrad(ctx *backend.Context, in []*tensor.Tensor, g *tensor.Tensor, needX, needW bool) ([]*tensor.Tensor, error) {
	var dx, dw *tensor.Tensor
	var err error
	if needX {
		dx, err = exec1(ctx, backend.OpMatMul, g, in[1])
		if err != nil {
			return nil, err
		}
	}
	if needW {
		gt, err := g.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		dw, err = exec1(ctx, backend.OpMatMul, gt, in[0])
		if err != nil {
			return nil, err
		}
	}
	return []*tensor.Tensor{dx, dw}, nil
}
