package nn

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type residentProjectionInto interface {
	QMatMulInto(x, out *tensor.Tensor) error
}

type residentProjectionGroupInto interface {
	QMatMulResidentGroupInto(x *tensor.Tensor, weights []backend.ResidentWeight, out [3]*tensor.Tensor) (bool, error)
}

// QuantProjectionWorkspace holds single-row destinations for one eager
// CPUQ8K sequence. The zero value is ready to use. Calls are sequential and
// their results may be overwritten by the next projection of the same kind.
type QuantProjectionWorkspace struct {
	strictBatch bool
	single      *tensor.Tensor
	group       [3]*tensor.Tensor
}

// NewStrictBatchProjectionWorkspace requires native packed quantized
// projections. A block that needs a fallback returns ErrQuantUnsupported
// so a speculative decoder can discard it and retry one token.
func NewStrictBatchProjectionWorkspace() *QuantProjectionWorkspace {
	return &QuantProjectionWorkspace{strictBatch: true}
}

// Project computes a single projection using the workspace's single destination.
func (w *QuantProjectionWorkspace) Project(ctx *backend.Context, layer *QuantLinear, x *tensor.Tensor) (*tensor.Tensor, error) {
	return layer.forwardOn(quantProjectionBackend(ctx), x, w.forContext(ctx))
}

// TryGroup computes independent resident projections into the group destinations.
func (w *QuantProjectionWorkspace) TryGroup(ctx *backend.Context, x *tensor.Tensor, layers ...*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	return tryResidentQuantGroupOn(ctx, x, nil, layers, w.forContext(ctx))
}

func (w *QuantProjectionWorkspace) forContext(ctx *backend.Context) *QuantProjectionWorkspace {
	if w == nil || ctx == nil || ctx.Backend == nil || ctx.Backend.Name() != backend.CPUQ8K ||
		ctx.Recorder != nil || ctx.HasOpBackendOverrides() {
		return nil
	}
	return w
}

func projectionBuffer(slot **tensor.Tensor, width int) *tensor.Tensor {
	if *slot == nil || (*slot).Shape()[1] != width {
		*slot = tensor.New(tensor.F32, tensor.Shape{1, width})
	}
	return *slot
}
