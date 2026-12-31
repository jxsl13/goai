// Package preference implements preference losses and policy gradients.
package preference

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

var scratch = tensor.NewPool()

type objective struct {
	op                         backend.Op
	combined                   bool
	beta, alpha, gamma, lambda float64
}

// Run computes the mean loss for a nil seed, otherwise its VJP. References
// never receive a gradient. Mixed inputs use FP64 without narrowing either
// member of a pair.
func Run(op backend.Op, in []*tensor.Tensor, attrs backend.Attrs, seed *tensor.Tensor) ([]*tensor.Tensor, error) {
	return evaluate(op, in, attrs, seed, false)
}

// LossAndGrad returns policy gradients followed by the detached scalar
// loss. Slots for frozen operands remain nil.
func LossAndGrad(op backend.Op, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	return evaluate(op, in, attrs, nil, true)
}

func evaluate(op backend.Op, in []*tensor.Tensor, attrs backend.Attrs, seed *tensor.Tensor, combined bool) ([]*tensor.Tensor, error) {
	p := objective{op: op, combined: combined}
	count := 2
	switch op {
	case backend.OpKTO:
		count = 3
	case backend.OpDPO:
		a, _ := attrs.(backend.DPOAttrs)
		p.beta = a.WithDefaults().Beta
		count = 4
	case backend.OpIPO:
		a, _ := attrs.(backend.IPOAttrs)
		p.beta = a.WithDefaults().Beta
		count = 4
	case backend.OpSimPO:
		a, _ := attrs.(backend.SimPOAttrs)
		a = a.WithDefaults()
		p.beta, p.gamma = a.Beta, a.Gamma
	case backend.OpCPO:
		a, _ := attrs.(backend.CPOAttrs)
		a = a.WithDefaults()
		p.beta, p.alpha = a.Beta, a.Alpha
	case backend.OpORPO:
		a, _ := attrs.(backend.ORPOAttrs)
		p.lambda = a.WithDefaults().Lambda
	default:
		return nil, fmt.Errorf("unsupported pair objective %v", op)
	}
	if len(in) != count || in[0] == nil || in[0].Ndim() != 1 || in[0].Numel() == 0 {
		return nil, fmt.Errorf("%v requires %d nonempty vectors", op, count)
	}
	dt := in[0].Dtype()
	for _, x := range in {
		if x == nil || !x.Shape().Equal(in[0].Shape()) {
			return nil, fmt.Errorf("%v requires matching vector lengths", op)
		}
		if x.Dtype() != dt {
			dt = tensor.F64
		}
	}
	var out []*tensor.Tensor
	if op == backend.OpKTO {
		a, _ := attrs.(backend.KTOAttrs)
		if dt == tensor.F32 {
			out = kto[float32](a.WithDefaults(), combined, in, seed, dt)
		} else {
			out = kto[float64](a.WithDefaults(), combined, in, seed, tensor.F64)
		}
	} else if dt == tensor.F32 {
		out = run[float32](p, in, seed, dt)
	} else {
		out = run[float64](p, in, seed, tensor.F64)
	}
	// Only gradient slots need narrowing. The scalar is already in the policy dtype.
	if seed != nil || combined {
		for i, y := range out[:len(in)] {
			if y != nil && y.Dtype() != in[i].Dtype() {
				out[i] = y.Cast(in[i].Dtype())
			}
		}
	}
	return out, nil
}

func data[T float32 | float64](x *tensor.Tensor, dt tensor.Dtype) []T {
	if x.Dtype() != dt {
		x = x.Cast(dt)
	} else if !x.IsContiguous() {
		x = x.Contiguous()
	}
	start, n := x.Offset(), x.Numel()
	if dt == tensor.F32 {
		return any(x.Storage().F32()[start:][:n]).([]T)
	}
	return any(x.Storage().F64()[start:][:n]).([]T)
}

type batch[T float32 | float64] struct {
	objective
	w, l, rw, rl, dw, dl []T
	scale                float64
	terms                []float64
}

func run[T float32 | float64](p objective, in []*tensor.Tensor, seed *tensor.Tensor, dt tensor.Dtype) []*tensor.Tensor {
	if p.op == backend.OpIPO {
		return ipo[T](p, in, seed, dt)
	}
	b := batch[T]{objective: p, w: data[T](in[0], dt), l: data[T](in[1], dt)}
	if len(in) == 4 {
		b.rw, b.rl = data[T](in[2], dt), data[T](in[3], dt)
	}
	n := len(b.w)
	var out []*tensor.Tensor
	if seed != nil || p.combined {
		size := len(in)
		if p.combined {
			size++
		}
		out = make([]*tensor.Tensor, size)[:len(in)]
		out[0], out[1] = tensor.New(dt, in[0].Shape()), tensor.New(dt, in[1].Shape())
		b.dw, b.dl = data[T](out[0], dt), data[T](out[1], dt)
		g := 1.0
		if seed != nil {
			g = seed.AtF64()
		}
		if p.op == backend.OpDPO {
			g *= p.beta
		}
		b.scale = g / float64(n)
	}
	var total float64
	// Distribute the transcendental work and sum individual terms in order.
	if n < 4096 || runtime.GOMAXPROCS(0) == 1 {
		total = b.rangePairs(0, n)
	} else {
		if seed == nil {
			b.terms = scratch.Alloc(tensor.F64, n).([]float64)
			defer scratch.Free(b.terms)
		}
		parallel.Rows(n, func(lo, hi int) { b.rangePairs(lo, hi) })
		for _, v := range b.terms {
			total += v
		}
	}
	if seed == nil {
		out = append(out, tensor.Full(in[0].Dtype(), tensor.Shape{}, total/float64(n)))
	}
	return out
}

// IPO has no transcendental work. Keep its ordered multiply-add chain
// and avoid worker setup and the logistic kernels' temporary buffers.
func ipo[T float32 | float64](p objective, in []*tensor.Tensor, seed *tensor.Tensor, dt tensor.Dtype) []*tensor.Tensor {
	w, l := data[T](in[0], dt), data[T](in[1], dt)
	rw, rl := data[T](in[2], dt), data[T](in[3], dt)
	n := len(w)
	target := 1 / (2 * p.beta)
	if p.combined {
		a, c := tensor.New(dt, in[0].Shape()), tensor.New(dt, in[1].Shape())
		dw, dl := data[T](a, dt), data[T](c, dt)
		scale := 2 / float64(n)
		var total float64
		for i, v := range w {
			h := (float64(v) - float64(rw[i])) - (float64(l[i]) - float64(rl[i]))
			d := h - target
			total += d * d
			g := scale * d
			dw[i], dl[i] = T(g), T(-g)
		}
		return []*tensor.Tensor{a, c, nil, nil, tensor.Full(in[0].Dtype(), tensor.Shape{}, total/float64(n))}
	}
	if seed == nil {
		var total float64
		for i, v := range w {
			h := (float64(v) - float64(rw[i])) - (float64(l[i]) - float64(rl[i]))
			d := h - target
			total += d * d
		}
		return []*tensor.Tensor{tensor.Full(in[0].Dtype(), tensor.Shape{}, total/float64(n))}
	}
	a, c := tensor.New(dt, in[0].Shape()), tensor.New(dt, in[1].Shape())
	dw, dl := data[T](a, dt), data[T](c, dt)
	scale := seed.AtF64() * 2 / float64(n)
	for i, v := range w {
		h := (float64(v) - float64(rw[i])) - (float64(l[i]) - float64(rl[i]))
		d := scale * (h - target)
		dw[i], dl[i] = T(d), T(-d)
	}
	return []*tensor.Tensor{a, c, nil, nil}
}

func exp(x []float64) {
	if !simd.TryExpScaledF64Exact(x, x, 1) {
		for i, v := range x {
			x[i] = math.Exp(v)
		}
	}
}

const tile = 128

func (b *batch[T]) rangePairs(lo, hi int) float64 {
	var total float64
	var margins, exps, pw, pl [tile]float64
	for off := lo; off < hi; off += tile {
		n := min(hi-off, tile)
		switch b.op {
		case backend.OpDPO:
			for j := range n {
				i := off + j
				margins[j] = b.beta * ((float64(b.w[i]) - float64(b.rw[i])) - (float64(b.l[i]) - float64(b.rl[i])))
			}
		case backend.OpORPO:
			for j := range n {
				pw[j], pl[j] = float64(b.w[off+j]), float64(b.l[off+j])
			}
			exp(pw[:n])
			exp(pl[:n])
			for j := range n {
				i := off + j
				margins[j] = (float64(b.w[i]) - float64(b.l[i])) - (math.Log1p(-pw[j]) - math.Log1p(-pl[j]))
			}
		case backend.OpSimPO:
			for j := range n {
				i := off + j
				margins[j] = b.beta*(float64(b.w[i])-float64(b.l[i])) - b.gamma
			}
		case backend.OpCPO:
			for j := range n {
				i := off + j
				margins[j] = b.beta * (float64(b.w[i]) - float64(b.l[i]))
			}
		}
		// DPO uses the stable sigmoid of the reversed margin. The remaining
		// gradients use the direct reciprocal to preserve their rounding.
		if b.dw == nil || b.op == backend.OpDPO || b.combined {
			for j, z := range margins[:n] {
				exps[j] = -math.Abs(z)
			}
		} else {
			copy(exps[:n], margins[:n])
		}
		exp(exps[:n])
		if b.dw == nil || b.combined {
			for j, e := range exps[:n] {
				i := off + j
				v := math.Log1p(e)
				if margins[j] < 0 {
					v = -margins[j] + v
				}
				switch b.op {
				case backend.OpCPO:
					if b.alpha != 0 {
						v = v + b.alpha*(-float64(b.w[i]))
					}
				case backend.OpORPO:
					v = -float64(b.w[i]) + b.lambda*v
				}
				if b.terms != nil {
					b.terms[i] = v
				} else {
					total += v
				}
			}
		}
		if b.dw != nil {
			// DPO can reuse exp(-abs(margin)) directly. The other VJPs
			// require exp(margin) to retain the direct reciprocal's rounding.
			if b.combined && b.op != backend.OpDPO {
				copy(exps[:n], margins[:n])
				exp(exps[:n])
			}
			for j, e := range exps[:n] {
				i := off + j
				s := 1 / (1 + e)
				switch b.op {
				case backend.OpDPO:
					if margins[j] > 0 {
						s = e / (1 + e)
					}
					b.dw[i], b.dl[i] = T(-b.scale*s), T(b.scale*s)
				case backend.OpCPO:
					b.dw[i], b.dl[i] = T(b.scale*(-b.beta*s-b.alpha)), T(b.scale*(b.beta*s))
				case backend.OpSimPO:
					b.dw[i], b.dl[i] = T(b.scale*(-b.beta*s)), T(b.scale*(b.beta*s))
				case backend.OpORPO:
					b.dw[i], b.dl[i] = T(b.scale*(-1-b.lambda*s/(1-pw[j]))), T(b.scale*(b.lambda*s/(1-pl[j])))
				}
			}
		}
	}
	return total
}
