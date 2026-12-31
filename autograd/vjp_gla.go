package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	RegisterVJP(backend.OpGLA, func(ctx *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return backend.Execute(ctx, backend.OpGLABackward, []*tensor.Tensor{in[0], in[1], in[2], in[3], g}, nil)
	})
}
