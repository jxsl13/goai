package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostdora"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// DoRAWorkspace runs detached FP32 [DoRALinear] training with a frozen
// base. It differentiates through the column norms. Use one workspace
// per outstanding forward pass. Do not copy it or use it concurrently.
// Results are borrowed until the next Forward. Use DoRALinear.Forward
// on a tape when recording a graph or using gradient hooks.
type DoRAWorkspace struct {
	adapterProducts
	layer                *DoRALinear
	base, a, b, m        *tensor.Tensor
	at, bt, wt           *tensor.Tensor
	v, weight, y         *tensor.Tensor
	da, db, dm, dx, ones *tensor.Tensor
	norms, dots, scales  []float64
	x                    *tensor.Tensor
	alpha                float64
}

// NewDoRAWorkspace binds a registered CPU or BLAS backend and fixed
// batch row count. The workspace holds two full weight matrices. Update
// the trainable tensors in place between passes to preserve their views.
func NewDoRAWorkspace(be backend.Backend, l *DoRALinear, rows int) (*DoRAWorkspace, error) {
	if l == nil {
		return nil, fmt.Errorf("nn: missing DoRA layer")
	}
	if err := validateAdapter(be, &LoRALinear{W: l.W, A: l.A, B: l.B, R: l.R}, rows); err != nil {
		return nil, err
	}
	cols := l.W.Shape()[1]
	if l.M == nil || l.M.Device() != tensor.CPU() || l.M.Dtype() != tensor.F32 || !l.M.Shape().Equal(tensor.Shape{cols}) {
		return nil, fmt.Errorf("nn: DoRA workspace needs an FP32 magnitude vector of length %d", cols)
	}
	w := &DoRAWorkspace{
		adapterProducts: adapterProducts{ctx: backend.NewContext().WithBackend(be)},
		layer:           l, base: l.W, a: l.A, b: l.B, m: l.M,
		v: tensor.ZerosLike(l.W), weight: tensor.ZerosLike(l.W), y: tensor.New(tensor.F32, tensor.Shape{rows, cols}),
		da: tensor.ZerosLike(l.A), db: tensor.ZerosLike(l.B), dm: tensor.ZerosLike(l.M),
		norms: make([]float64, cols), dots: make([]float64, cols), scales: make([]float64, cols),
	}
	w.at, _ = w.a.Transpose(0, 1)
	w.bt, _ = w.b.Transpose(0, 1)
	w.wt, _ = w.weight.Transpose(0, 1)
	return w, nil
}

// Forward computes the adapted projection and saves its column norms.
// Keep the input and layer unchanged through Backward. A new call
// discards the previous pending pass. Workspace results cannot serve as x.
func (w *DoRAWorkspace) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	w.x = nil
	l := w.layer
	if l == nil || l.W != w.base || l.A != w.a || l.B != w.b || l.M != w.m || l.R != w.a.Shape()[1] ||
		!validAdapterInput(x, w.y.Shape()[0], w.base.Shape()[0], w.da, w.db, w.dm, w.dx, w.y) || x == w.a || x == w.b || x == w.base {
		return nil, fmt.Errorf("nn: invalid DoRA workspace input or changed layer")
	}
	if err := w.product(w.v, w.a, w.b); err != nil {
		return nil, err
	}
	w.alpha = backend.AXPYAttrs{Alpha: l.Alpha / float64(l.R)}.WithDefaults().Alpha
	rows, cols := w.v.Shape()[0], w.v.Shape()[1]
	v, base := w.v.Storage().F32(), w.base.Contiguous().Storage().F32()
	m, weight := w.m.Contiguous().Storage().F32(), w.weight.Storage().F32()
	parallel.Rows(cols, func(lo, hi int) {
		hostdora.Weights(weight, v, base, m[lo:hi], w.norms[lo:hi], w.alpha, rows, cols, lo, hi)
	})
	if err := w.product(w.y, x, w.weight); err != nil {
		return nil, err
	}
	w.x = x
	return w.y, nil
}

// Backward consumes the pending pass, returning gradients for A, B, M
// and optionally x. A nil cotangent seeds ones. The cotangent may be the
// forward result but must not overlap a workspace gradient.
func (w *DoRAWorkspace) Backward(dy *tensor.Tensor, needInput bool) (da, db, dm, dx *tensor.Tensor, err error) {
	x := w.x
	w.x = nil
	if x == nil || dy != nil && !validAdapterInput(dy, w.y.Shape()[0], w.y.Shape()[1], w.da, w.db, w.dm, w.dx) {
		return nil, nil, nil, nil, fmt.Errorf("nn: missing DoRA forward or invalid cotangent")
	}
	if dy == nil {
		if w.ones == nil {
			w.ones = tensor.OnesLike(w.y)
		}
		dy = w.ones
	}
	// Consume W' before replacing it with dW' and then d(AB).
	if needInput {
		if w.dx == nil {
			w.dx = tensor.ZerosLike(x)
		}
		if err = w.product(w.dx, dy, w.wt); err != nil {
			return nil, nil, nil, nil, err
		}
		dx = w.dx
	}
	xt, _ := x.Transpose(0, 1)
	if err = w.product(w.weight, xt, dy); err != nil {
		return nil, nil, nil, nil, err
	}
	w.directionGradient()
	if err = w.product(w.da, w.weight, w.bt); err != nil {
		return nil, nil, nil, nil, err
	}
	if err = w.product(w.db, w.at, w.weight); err != nil {
		return nil, nil, nil, nil, err
	}
	return w.da, w.db, w.dm, dx, nil
}

func (w *DoRAWorkspace) directionGradient() {
	rows, cols := w.v.Shape()[0], w.v.Shape()[1]
	v, g := w.v.Storage().F32(), w.weight.Storage().F32()
	m, dm := w.m.Contiguous().Storage().F32(), w.dm.Storage().F32()
	parallel.Rows(cols, func(lo, hi int) {
		hostdora.Gradient(g, v, g, m[lo:hi], dm[lo:hi], w.norms[lo:hi], w.dots[lo:hi], w.scales[lo:hi], float32(w.alpha), rows, cols, lo, hi)
	})
}
