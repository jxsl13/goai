package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// LoRAWorkspace runs detached FP32 [LoRALinear] training with reusable
// buffers. Use one workspace per layer and outstanding forward pass.
// Do not copy it or use it concurrently. Results belong to the workspace
// and can be overwritten by the next Forward. Use LoRALinear.Forward on
// a tape instead for hooks, recording or gradients of the base weight.
type LoRAWorkspace struct {
	adapterProducts
	layer                     *LoRALinear
	base, a, b                *tensor.Tensor
	wt, at, bt, xat           *tensor.Tensor
	y, xa, delta, dxa, da, db *tensor.Tensor
	dx, baseDX, ones          *tensor.Tensor
	x, xt                     *tensor.Tensor
	alpha                     float64
}

// NewLoRAWorkspace binds a fixed row count and a registered CPU or BLAS
// backend. Update A and B in place between steps. Replacing a matrix
// requires a new workspace because the workspace holds transpose views.
func NewLoRAWorkspace(be backend.Backend, l *LoRALinear, rows int) (*LoRAWorkspace, error) {
	if err := validateAdapter(be, l, rows); err != nil {
		return nil, err
	}
	out := l.W.Shape()[1]
	w := &LoRAWorkspace{adapterProducts: adapterProducts{ctx: backend.NewContext().WithBackend(be)}, layer: l, base: l.W, a: l.A, b: l.B,
		y: tensor.New(tensor.F32, tensor.Shape{rows, out}), delta: tensor.New(tensor.F32, tensor.Shape{rows, out}),
		xa: tensor.New(tensor.F32, tensor.Shape{rows, l.R}), dxa: tensor.New(tensor.F32, tensor.Shape{rows, l.R}),
		da: tensor.New(tensor.F32, l.A.Shape()), db: tensor.New(tensor.F32, l.B.Shape())}
	// All four tensors are rank two.
	w.wt, _ = l.W.Transpose(0, 1)
	w.at, _ = l.A.Transpose(0, 1)
	w.bt, _ = l.B.Transpose(0, 1)
	w.xat, _ = w.xa.Transpose(0, 1)
	return w, nil
}

type adapterProducts struct {
	ctx    *backend.Context
	inputs [2]*tensor.Tensor
	output [1]*tensor.Tensor
}

func validateAdapter(be backend.Backend, l *LoRALinear, rows int) error {
	cpu, ok := backend.Get(backend.CPU)
	blas, has := backend.Get(backend.BLAS)
	if !(ok && be == cpu || has && be == blas) {
		return fmt.Errorf("nn: adapter workspace requires CPU or BLAS")
	}
	if l == nil || rows <= 0 || l.R <= 0 {
		return fmt.Errorf("nn: invalid adapter layer, rows or rank")
	}
	for _, p := range []*tensor.Tensor{l.W, l.A, l.B} {
		if p == nil || p.Device() != tensor.CPU() || p.Dtype() != tensor.F32 || p.Ndim() != 2 {
			return fmt.Errorf("nn: adapter workspace requires FP32 host matrices")
		}
	}
	in, out := l.W.Shape()[0], l.W.Shape()[1]
	if l.R > min(in, out) || !l.A.Shape().Equal(tensor.Shape{in, l.R}) ||
		!l.B.Shape().Equal(tensor.Shape{l.R, out}) || l.W == l.A || l.W == l.B || l.A == l.B {
		return fmt.Errorf("nn: adapter workspace needs distinct compatible matrices")
	}
	return nil
}

func (w *adapterProducts) product(out, a, b *tensor.Tensor) error {
	// Both registered host kernels consume the descriptors synchronously.
	w.inputs[0], w.inputs[1], w.output[0] = a, b, out
	err := backend.ExecuteInto(w.ctx, backend.OpMatMul, w.inputs[:], w.output[:], nil)
	w.inputs[0], w.inputs[1], w.output[0] = nil, nil, nil
	return err
}

func validAdapterInput(x *tensor.Tensor, rows, cols int, gradients ...*tensor.Tensor) bool {
	if x == nil || x.Device() != tensor.CPU() || x.Dtype() != tensor.F32 || !x.Shape().Equal(tensor.Shape{rows, cols}) {
		return false
	}
	for _, buf := range gradients {
		if buf != nil && strided.OverlapF32(buf.Storage().F32(), x.Storage().F32()) {
			return false
		}
	}
	return true
}

// Forward computes the base and adapter projections afresh. Keep x and
// the layer matrices unchanged through Backward. A new call discards
// the previous pending pass. Workspace results cannot serve as x.
func (w *LoRAWorkspace) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if err := w.checkInput(x); err != nil {
		return nil, err
	}
	if err := w.product(w.y, x, w.base); err != nil {
		return nil, err
	}
	return w.forwardAdapter(x, nil, w.y)
}

func (w *LoRAWorkspace) checkInput(x *tensor.Tensor) error {
	w.x, w.xt = nil, nil
	l := w.layer
	if l == nil || l.W != w.base || l.A != w.a || l.B != w.b || l.R != w.xa.Shape()[1] ||
		!validAdapterInput(x, w.y.Shape()[0], w.base.Shape()[0], w.da, w.db, w.dx, w.y) || x == l.W || x == l.A || x == l.B {
		return fmt.Errorf("nn: invalid LoRA workspace input or changed layer")
	}
	return nil
}

func (w *LoRAWorkspace) forwardAdapter(x, xt, base *tensor.Tensor) (*tensor.Tensor, error) {
	l := w.layer
	if err := w.product(w.xa, x, l.A); err != nil {
		return nil, err
	}
	if err := w.product(w.delta, w.xa, l.B); err != nil {
		return nil, err
	}
	w.alpha = backend.AXPYAttrs{Alpha: l.Alpha / float64(l.R)}.WithDefaults().Alpha
	y, delta := w.y.Storage().F32(), w.delta.Storage().F32()
	frozen := base.Storage().F32()
	for i := adapterAddPrefix(y, frozen, delta, w.alpha); i < len(delta); i++ {
		y[i] = float32(w.alpha*float64(delta[i]) + float64(frozen[i]))
	}
	w.x, w.xt = x, xt
	return w.y, nil
}

// Backward consumes the last successful Forward and returns gradients of
// A, B and optionally x. A nil cotangent seeds ones as in Tape.BackwardOnce.
// The cotangent may be the forward result but must not overlap a workspace
// gradient. The returned gradients are overwritten, never accumulated.
func (w *LoRAWorkspace) Backward(dy *tensor.Tensor, needInput bool) (da, db, dx *tensor.Tensor, err error) {
	x, xt := w.x, w.xt
	w.x, w.xt = nil, nil
	if x == nil || dy != nil && !validAdapterInput(dy, w.y.Shape()[0], w.y.Shape()[1], w.da, w.db, w.dx) {
		return nil, nil, nil, fmt.Errorf("nn: missing LoRA forward or invalid cotangent")
	}
	// Reuse the dead delta for the scaled cotangent. The tape scales in FP32.
	scaled := w.delta.Storage().F32()
	alpha := float32(w.alpha)
	if dy == nil {
		for i := range scaled {
			scaled[i] = alpha
		}
		if needInput {
			if w.ones == nil {
				w.ones = tensor.Ones(tensor.F32, w.y.Shape())
			}
			dy = w.ones
		}
	} else {
		src := dy.Contiguous().Storage().F32()
		for i := adapterScalePrefix(scaled, src, alpha); i < len(scaled); i++ {
			scaled[i] = src[i] * alpha
		}
	}
	if err = w.product(w.db, w.xat, w.delta); err != nil {
		return nil, nil, nil, err
	}
	if err = w.product(w.dxa, w.delta, w.bt); err != nil {
		return nil, nil, nil, err
	}
	if xt == nil {
		xt, _ = x.Transpose(0, 1)
	}
	if err = w.product(w.da, xt, w.dxa); err != nil {
		return nil, nil, nil, err
	}
	if needInput {
		if w.dx == nil {
			w.dx = tensor.New(tensor.F32, x.Shape())
			w.baseDX = tensor.New(tensor.F32, x.Shape())
		}
		if err = w.product(w.dx, w.dxa, w.at); err != nil {
			return nil, nil, nil, err
		}
		if err = w.product(w.baseDX, dy, w.wt); err != nil {
			return nil, nil, nil, err
		}
		dst := w.dx.Storage().F32()
		for i, v := range w.baseDX.Storage().F32() {
			dst[i] += v
		}
		dx = w.dx
	}
	return w.da, w.db, dx, nil
}
