package autograd

import (
	"reflect"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// A broadcast channel scale needs only a vector of gradients. Compute
// each rounded product once and reduce it immediately in row order.
// Keep custom backends, recording and explicit routing on normal dispatch.
func productGradient(ctx *backend.Context, g, x *tensor.Tensor, shape tensor.Shape) (*tensor.Tensor, error) {
	if !g.Shape().Equal(shape) && g.Numel() >= 4096 && isBroadcastSuffix(g.Shape(), shape) &&
		g.Shape().Equal(x.Shape()) && g.Dtype() == x.Dtype() && g.IsContiguous() && x.IsContiguous() &&
		ctx != nil && ctx.Recorder == nil && !ctx.HasOpBackendOverrides() && supportsChannelProduct(g.Dtype(), shape.Numel()) {
		if cpu, ok := backend.Get(backend.CPU); ok && reflect.TypeOf(cpu).Comparable() && ctx.Backend == cpu {
			dst := tensor.New(g.Dtype(), shape)
			if productSum(dst, g, x) {
				return dst, nil
			}
		}
	}
	full, err := exec1(ctx, backend.OpMul, g, x)
	if err != nil {
		return nil, err
	}
	return bcastReduce(full, shape), nil
}
