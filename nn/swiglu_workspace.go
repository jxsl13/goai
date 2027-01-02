package nn

import (
	"fmt"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// SwiGLUWorkspace runs a fixed-size CPU [SwiGLU] forward and backward
// pass with reusable outputs. Results belong to the workspace and remain
// valid until the next Forward. Do not copy it or use it concurrently.
// Use SwiGLU.Forward on a tape for hooks, recording or shared parameters.
type SwiGLUWorkspace struct {
	other                             adapterProducts
	layer                             *SwiGLU
	ctx                               *backend.Context
	params, transposed                [3]*tensor.Tensor
	inputs                            [2]*tensor.Tensor
	outputs                           [1]*tensor.Tensor
	gate, act, up, hidden, hiddenT, y *tensor.Tensor
	x, da, ones                       *tensor.Tensor
	dw                                [3]*tensor.Tensor
	dx, dxUp, dxGate                  *tensor.Tensor
}

// NewSwiGLUWorkspace binds a registered CPU backend, three distinct
// parameter matrices and a positive row count. The matrices may be
// updated in place between steps. Replacing them requires a new workspace.
func NewSwiGLUWorkspace(be backend.Backend, l *SwiGLU, rows int) (*SwiGLUWorkspace, error) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok || be != cpu || l == nil || rows <= 0 {
		return nil, fmt.Errorf("nn: invalid SwiGLU workspace backend, layer or rows")
	}
	params := [3]*tensor.Tensor{l.Wgate, l.Wup, l.Wdown}
	for i, p := range params {
		if p == nil || p.Device() != tensor.CPU() || p.Ndim() != 2 || p.Numel() == 0 || p.Dtype() != l.Wgate.Dtype() {
			return nil, fmt.Errorf("nn: SwiGLU workspace requires same-dtype host matrices")
		}
		for _, q := range params[:i] {
			if gateOverlap(p, q) {
				return nil, fmt.Errorf("nn: SwiGLU workspace requires independent parameters")
			}
		}
	}
	dim, hidden := l.Wgate.Shape()[0], l.Wgate.Shape()[1]
	if !l.Wup.Shape().Equal(l.Wgate.Shape()) || !l.Wdown.Shape().Equal(tensor.Shape{hidden, dim}) {
		return nil, fmt.Errorf("nn: incompatible SwiGLU workspace matrices")
	}
	dt := l.Wgate.Dtype()
	newHidden := func() *tensor.Tensor { return tensor.New(dt, tensor.Shape{rows, hidden}) }
	w := &SwiGLUWorkspace{ctx: backend.NewContext().WithBackend(be), layer: l, params: params, gate: newHidden(), act: newHidden(), up: newHidden(), hidden: newHidden(), y: tensor.New(dt, tensor.Shape{rows, dim})}
	w.other.ctx = w.ctx
	for i, p := range params {
		w.transposed[i], _ = p.Transpose(0, 1)
	}
	w.hiddenT, _ = w.hidden.Transpose(0, 1)
	return w, nil
}

func gateOverlap(x, y *tensor.Tensor) bool {
	return y != nil && (x.Storage() == y.Storage() || x.Dtype() == tensor.F32 && y.Dtype() == tensor.F32 && strided.OverlapF32(x.Storage().F32(), y.Storage().F32()))
}

func (w *SwiGLUWorkspace) valid(x *tensor.Tensor) bool {
	l := w.layer
	if l == nil || w.params != [3]*tensor.Tensor{l.Wgate, l.Wup, l.Wdown} || x == nil || x.Device() != tensor.CPU() || x.Dtype() != w.y.Dtype() || !x.Shape().Equal(w.y.Shape()) {
		return false
	}
	for _, p := range w.dw {
		if gateOverlap(x, p) {
			return false
		}
	}
	return !gateOverlap(x, w.dx)
}

func (w *SwiGLUWorkspace) apply(op backend.Op, out, a, b *tensor.Tensor) error {
	w.inputs[0], w.inputs[1], w.outputs[0] = a, b, out
	n := 2
	if b == nil {
		n = 1
	}
	err := backend.ExecuteInto(w.ctx, op, w.inputs[:n], w.outputs[:], nil)
	w.inputs[0], w.inputs[1], w.outputs[0] = nil, nil, nil
	return err
}

// Forward computes the layer on x shaped [rows, dim]. Keep x and
// the weights unchanged until Backward. A new Forward discards any
// pending pass. Workspace results cannot be used as x.
func (w *SwiGLUWorkspace) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	w.x = nil
	if !w.valid(x) || gateOverlap(x, w.y) {
		return nil, fmt.Errorf("nn: invalid SwiGLU input or changed parameters")
	}
	for _, p := range w.params {
		if gateOverlap(x, p) {
			return nil, fmt.Errorf("nn: input overlaps SwiGLU weights")
		}
	}
	if err := w.apply(backend.OpMatMul, w.gate, x, w.params[0]); err != nil {
		return nil, err
	}
	if err := w.apply(backend.OpSiLU, w.act, w.gate, nil); err != nil {
		return nil, err
	}
	if err := w.apply(backend.OpMatMul, w.up, x, w.params[1]); err != nil {
		return nil, err
	}
	if err := w.apply(backend.OpMul, w.hidden, w.act, w.up); err != nil {
		return nil, err
	}
	if err := w.apply(backend.OpMatMul, w.y, w.hidden, w.params[2]); err != nil {
		return nil, err
	}
	w.x = x
	return w.y, nil
}

// Backward consumes the last successful Forward and returns gradients
// in Params order (gate, up, down) followed by the optional input gradient.
// A nil dy seeds ones. The forward output can serve as dy. The first
// backward pass allocates gradient buffers, overwritten on later passes.
func (w *SwiGLUWorkspace) Backward(dy *tensor.Tensor, needInput bool) (dGate, dUp, dDown, dx *tensor.Tensor, err error) {
	x := w.x
	w.x = nil
	if x == nil || !w.valid(x) || dy != nil && !w.valid(dy) {
		return nil, nil, nil, nil, fmt.Errorf("nn: missing SwiGLU forward, changed weights or invalid cotangent")
	}
	dt := x.Dtype()
	if dy == nil {
		if w.ones == nil {
			w.ones = tensor.Ones(dt, w.y.Shape())
		}
		dy = w.ones
	}
	if w.da == nil {
		w.da = tensor.New(dt, w.act.Shape())
		for i, p := range w.params {
			w.dw[i] = tensor.New(dt, p.Shape())
		}
	}
	if needInput && w.dx == nil {
		w.dx = tensor.New(dt, x.Shape())
		w.dxUp = tensor.New(dt, x.Shape())
		w.dxGate = tensor.New(dt, x.Shape())
	}
	// dDown still reads hidden, so keep dHidden in its own buffer
	// until both products finish. Then recycle hidden for dAct.
	if err = w.gradientPair(w.hidden, w.hiddenT, 2, dy, w.da); err != nil {
		return
	}
	if err = w.apply(backend.OpMul, w.hidden, w.da, w.up); err != nil {
		return
	}
	if err = w.apply(backend.OpMul, w.up, w.da, w.act); err != nil {
		return
	}
	if err = w.apply(backend.OpSiLUBackward, w.act, w.gate, w.hidden); err != nil {
		return
	}
	xt, _ := x.Transpose(0, 1)
	var upDX, gateDX *tensor.Tensor
	if needInput {
		upDX, gateDX = w.dxUp, w.dxGate
	}
	if err = w.gradientPair(x, xt, 1, w.up, upDX); err != nil {
		return
	}
	if err = w.gradientPair(x, xt, 0, w.act, gateDX); err != nil {
		return
	}
	if needInput {
		if err = w.apply(backend.OpAdd, w.dx, w.dxUp, w.dxGate); err != nil {
			return
		}
		dx = w.dx
	}
	return w.dw[0], w.dw[1], w.dw[2], dx, nil
}

// Follow the same backend eligibility decision as the tape's MatMul
// VJP. Each concurrent product owns its output and call descriptors.
func (w *SwiGLUWorkspace) gradientPair(x, xt *tensor.Tensor, index int, dy, dx *tensor.Tensor) error {
	if dx != nil {
		if b, ok := w.ctx.Backend.(interface {
			CanParallelMatMulGrad(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) bool
		}); ok && b.CanParallelMatMulGrad(w.ctx, x, w.params[index], dy) {
			var worker sync.WaitGroup
			var weightErr error
			worker.Go(func() { weightErr = w.other.product(w.dw[index], xt, dy) })
			err := w.apply(backend.OpMatMul, dx, dy, w.transposed[index])
			worker.Wait()
			if err != nil {
				return err
			}
			return weightErr
		}
		if err := w.apply(backend.OpMatMul, dx, dy, w.transposed[index]); err != nil {
			return err
		}
	}
	return w.apply(backend.OpMatMul, w.dw[index], xt, dy)
}
