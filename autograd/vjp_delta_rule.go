package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	RegisterVJP(backend.OpDeltaRule, func(ctx *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return backend.Execute(ctx, backend.OpDeltaRuleBackward, append(in[:len(in):len(in)], g), nil)
	})
}
