// Package policyclip evaluates tokenwise PPO and GRPO objectives on the host.
package policyclip

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

var scratch = tensor.NewPool()

// Loss computes the mean objective. False leaves mixed dtypes or
// invalid input to the reference backend for conversion and validation.
func Loss(in []*tensor.Tensor, eps, beta float64) (float64, bool) {
	return evaluate(in, eps, beta, 0, nil, true)
}

// LossAndGrad shares the two exponential tiles between loss and gradient.
func LossAndGrad(in []*tensor.Tensor, eps, beta float64) (*tensor.Tensor, *tensor.Tensor) {
	for _, x := range in {
		if x == nil || x.Device().Kind() != tensor.KindCPU {
			return nil, nil
		}
	}
	if len(in) != 3 && len(in) != 4 {
		return nil, nil
	}
	grad := tensor.New(in[0].Dtype(), in[0].Shape())
	value, ok := evaluate(in, eps, beta, 1, grad, true)
	if !ok {
		return nil, nil
	}
	return tensor.Full(in[0].Dtype(), tensor.Shape{}, value), grad
}

// Gradient differentiates only the new policy. The rollout probabilities,
// reference and advantages are frozen. Mixed operands use scalar access.
func Gradient(in []*tensor.Tensor, eps, beta, seed float64) *tensor.Tensor {
	x := in[0]
	grad := tensor.New(x.Dtype(), x.Shape())
	if _, ok := evaluate(in, eps, beta, seed, grad, false); ok {
		return grad
	}
	scale := seed / float64(x.Numel())
	for i := range x.Numel() {
		ln := x.AtF64(i)
		ratio := math.Exp(ln - in[1].AtF64(i))
		ds := slope(ratio, in[len(in)-1].AtF64(i), 1-eps, 1+eps)
		if len(in) == 4 {
			grad.SetF64(scale*(-ds+beta*(1-math.Exp(in[2].AtF64(i)-ln))), i)
		} else {
			grad.SetF64(-scale*ds, i)
		}
	}
	return grad
}

// Use the original branch at a tie, including exactly at a clip boundary.
// The comparison chain keeps NaN ratios unordered.
func slope(r, a, lo, hi float64) float64 {
	c := r
	if c > hi {
		c = hi
	}
	if c <= lo {
		c = lo
	}
	if r*a <= c*a || r > lo && r < hi {
		return a * r
	}
	return 0
}

func evaluate(in []*tensor.Tensor, eps, beta, seed float64, grad *tensor.Tensor, loss bool) (float64, bool) {
	if len(in) != 3 && len(in) != 4 {
		return 0, false
	}
	x := in[0]
	if x == nil || x.Ndim() != 1 || x.Numel() == 0 {
		return 0, false
	}
	for _, v := range in {
		if v == nil || v.Dtype() != x.Dtype() || !v.Shape().Equal(x.Shape()) {
			return 0, false
		}
	}
	switch x.Dtype() {
	case tensor.F32:
		return run[float32](in, eps, beta, seed, grad, loss), true
	case tensor.F64:
		return run[float64](in, eps, beta, seed, grad, loss), true
	}
	return 0, false
}

func data[T float32 | float64](x *tensor.Tensor) []T {
	if !x.IsContiguous() {
		x = x.Contiguous()
	}
	start, n := x.Offset(), x.Numel()
	if x.Dtype() == tensor.F32 {
		return any(x.Storage().F32()[start:][:n]).([]T)
	}
	return any(x.Storage().F64()[start:][:n]).([]T)
}

func run[T float32 | float64](in []*tensor.Tensor, eps, beta, seed float64, grad *tensor.Tensor, loss bool) float64 {
	p := policy[T]{loss: loss, x: data[T](in[0]), old: data[T](in[1]), adv: data[T](in[len(in)-1]), lo: 1 - eps, hi: 1 + eps, beta: beta}
	n := len(p.x)
	if len(in) == 4 {
		p.ref = data[T](in[2])
	}
	if grad != nil {
		p.dst = data[T](grad)
		p.scale = seed / float64(n)
	}
	if n < 4096 || runtime.GOMAXPROCS(0) == 1 {
		return -p.chunk(0, n) / float64(n)
	}
	// Keep the exact token order in the final reduction. No partial sums
	// are combined, so varying the worker count cannot change clipping.
	if loss {
		p.terms = scratch.Alloc(tensor.F64, n).([]float64)
		defer scratch.Free(p.terms)
	}
	parallel.Rows(n, func(lo, hi int) { p.chunk(lo, hi) })
	var total float64
	for _, v := range p.terms {
		total += v
	}
	return -total / float64(n)
}

type policy[T float32 | float64] struct {
	x, old, ref, adv, dst []T
	terms                 []float64
	loss                  bool
	lo, hi, beta, scale   float64
}

const tile = 256

func expDiff[T float32 | float64](dst []float64, x, y []T) {
	for i := range dst {
		dst[i] = float64(x[i]) - float64(y[i])
	}
	if !simd.TryExpScaledF64Exact(dst, dst, 1) {
		for i, v := range dst {
			dst[i] = math.Exp(v)
		}
	}
}

func (p *policy[T]) chunk(start, end int) float64 {
	var ratios, penalty [tile]float64
	var total float64
	for pos := start; pos < end; pos += tile {
		n := min(end-pos, tile)
		expDiff(ratios[:n], p.x[pos:], p.old[pos:])
		if p.ref != nil {
			expDiff(penalty[:n], p.ref[pos:], p.x[pos:])
		}
		for j, r := range ratios[:n] {
			i := pos + j
			a := float64(p.adv[i])
			if p.dst != nil {
				ds := slope(r, a, p.lo, p.hi)
				if p.ref != nil {
					p.dst[i] = T(p.scale * (-ds + p.beta*(1-penalty[j])))
				} else {
					p.dst[i] = T(-p.scale * ds)
				}
			}
			if !p.loss {
				continue
			}
			v := fmath.Min(r*a, fmath.Max(p.lo, fmath.Min(p.hi, r))*a)
			if p.ref != nil {
				d := float64(p.ref[i]) - float64(p.x[i])
				v -= p.beta * (penalty[j] - d - 1)
			}
			if p.terms != nil {
				p.terms[i] = v
			} else {
				total += v
			}
		}
	}
	return total
}
