package vision

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type cnnGraphBackend interface {
	CNNGraphF32([]*tensor.Tensor) (out []*tensor.Tensor, supported bool, err error)
}

type cnnGraphHostPlanner interface {
	CNNGraphHostBackend([]*tensor.Tensor) backend.Backend
}

type cnnParameterGradBackend interface {
	Conv2DParameterGradients(*backend.Context, []*tensor.Tensor, backend.Attrs) ([]*tensor.Tensor, error)
}

// cnnBackwardBackend specializes only the first convolution of the private
// objective tape. The forward context and all other gradients use the
// caller's backend.
type cnnBackwardBackend struct {
	backend.Backend
	params cnnParameterGradBackend
	images *tensor.Tensor
}

func (b *cnnBackwardBackend) Kernel(op backend.Op, dtype tensor.Dtype) (backend.Kernel, bool) {
	kernel, ok := b.Backend.Kernel(op, dtype)
	if !ok || op != backend.OpConv2DBackward || b.images == nil {
		return kernel, ok
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		if len(in) > 0 && in[0] == b.images {
			return b.params.Conv2DParameterGradients(ctx, in, attrs)
		}
		return kernel(ctx, in, attrs)
	}, true
}

// LossAndGrad evaluates mean hard-label cross-entropy and returns a gradient
// for every parameter in Params order. It owns a private tape when the backend
// does not support a fused objective.
func (m *CNN) LossAndGrad(ctx *backend.Context, images, targets *tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, error) {
	if m == nil || images == nil || targets == nil {
		return nil, nil, errors.New("vision: CNN.LossAndGrad needs a model, images, and targets")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, nil, errors.New("vision: CNN.LossAndGrad needs a context backend")
	}
	ctx, graphOut, err := m.executeCNNGraph(ctx, images, targets)
	if err != nil {
		return nil, nil, err
	}
	if graphOut != nil {
		return graphOut[0], graphOut[1:], nil
	}

	var parameterBackward *cnnBackwardBackend
	backward := ctx.Backend
	if params, ok := ctx.Backend.(cnnParameterGradBackend); ok {
		parameterBackward = &cnnBackwardBackend{Backend: ctx.Backend, params: params}
		backward = parameterBackward
	}
	tape := autograd.NewTapeOn(backward)
	recording := ctx.WithRecorder(tape)
	logits, err := m.Forward(recording, images)
	if err != nil {
		return nil, nil, err
	}
	loss, err := nn.CrossEntropy(recording, logits, targets)
	if err != nil {
		return nil, nil, err
	}
	params := m.Params()
	if parameterBackward != nil && !slices.Contains(params, images) {
		parameterBackward.images = images
	}
	if err := tape.Backward(loss); err != nil {
		return nil, nil, err
	}
	grads := make([]*tensor.Tensor, len(params))
	for i, p := range params {
		grads[i] = tape.Grad(p)
		if grads[i] == nil {
			return nil, nil, fmt.Errorf("vision: CNN parameter %d has no gradient", i)
		}
	}
	return loss, grads, nil
}

func (m *CNN) executeCNNGraph(ctx *backend.Context, images, targets *tensor.Tensor) (*backend.Context, []*tensor.Tensor, error) {
	if ctx == nil || ctx.Recorder != nil {
		return ctx, nil, nil
	}
	graph, ok := ctx.Backend.(cnnGraphBackend)
	if !ok {
		return ctx, nil, nil
	}
	for _, op := range []backend.Op{
		backend.OpConv2D, backend.OpReLU, backend.OpMaxPool2D, backend.OpAvgPool2D,
		backend.OpReshape, backend.OpMatMul, backend.OpAddBias, backend.OpCrossEntropy,
		backend.OpCrossEntropyBackward, backend.OpAddBiasBackward, backend.OpConv2DBackward,
	} {
		if _, overridden := ctx.OpBackendOverride(op); overridden {
			return ctx, nil, nil
		}
	}
	if m.relu == nil || m.Head == nil || m.Head.B == nil {
		return ctx, nil, nil
	}
	in := make([]*tensor.Tensor, 0, 4+2*len(m.Convs))
	in = append(in, images, targets)
	for _, conv := range m.Convs {
		if conv == nil || conv.W == nil || conv.W.Ndim() != 4 || conv.B == nil ||
			conv.Stride > 1 || conv.Stride < 0 || conv.Pad != conv.W.Shape()[2]/2 {
			return ctx, nil, nil
		}
		in = append(in, conv.W, conv.B)
	}
	in = append(in, m.Head.W, m.Head.B)
	want := 1
	if targets != nil {
		// Tape accumulates tied parameter occurrences into the same gradient.
		for i, parameter := range in[2:] {
			for _, earlier := range in[:i+2] {
				if parameter == earlier {
					return ctx, nil, nil
				}
			}
		}
		want += len(in) - 2
	}
	if planner, ok := graph.(cnnGraphHostPlanner); ok {
		if host := planner.CNNGraphHostBackend(in); host != nil {
			return ctx.WithBackend(host), nil, nil
		}
	}
	out, supported, err := graph.CNNGraphF32(in)
	if !supported {
		return ctx, nil, nil
	}
	if err != nil {
		return ctx, nil, err
	}
	if len(out) != want || out[0] == nil {
		return ctx, nil, fmt.Errorf("vision: CNN graph returned %d outputs, expected %d", len(out), want)
	}
	return ctx, out, nil
}
