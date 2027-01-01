package nn

import (
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func adamBF16Grad64NEON(p *float64, grad *uint16, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func sgdBF16Grad32NEON(p *float32, grad *uint16, velocity *float64, n int, lr, momentum float64) (done int)

//go:noescape
func sgdBF16Grad64NEON(p *float64, grad *uint16, velocity *float64, n int, lr, momentum float64) (done int)

func (u mixedUpdate) bf16Prefix(p, g *tensor.Tensor, lo, hi int) int {
	if u.sgd != nil && p.Dtype() == tensor.BF16 {
		return u.sgdBF16Prefix(p, g, lo, hi)
	}
	n := hi - lo
	if n < 64 || g.Dtype() != tensor.BF16 || p.Dtype().IsFloat16() {
		return 0
	}
	src := &flatHalf(g)[lo]
	if u.adam != nil && p.Dtype() == tensor.F64 {
		return adamBF16Grad64NEON(&flatF64(p)[lo], src, &u.m[lo], &u.v[lo], u.adam, n&^1)
	}
	// Tiled conversion won on large parallel SGD steps. Direct
	// widening won below the dispatch threshold and on one worker.
	if s := u.sgd; s != nil && (p.Numel() < parStepMinElems || runtime.GOMAXPROCS(0) == 1) {
		var velocity *float64
		if u.m != nil {
			velocity = &u.m[lo]
		}
		if p.Dtype() == tensor.F32 {
			return sgdBF16Grad32NEON(&flatF32(p)[lo], src, velocity, n&^3, s.LR, s.Momentum)
		}
		return sgdBF16Grad64NEON(&flatF64(p)[lo], src, velocity, n&^3, s.LR, s.Momentum)
	}
	return 0
}

//go:noescape
func lionMixed32NEON(p, grad *float32, m *float64, n int, b1, b2, c1, c2, lr, wd float64) (done int)

//go:noescape
func lionMixed64NEON(p, grad, m *float64, n int, b1, b2, c1, c2, lr, wd float64) (done int)

func lionMixedPrefix[T float32 | float64](p, g []T, m []float64, l *Lion) int {
	n := len(p) &^ 1
	if n < 64 {
		return 0
	}
	if a, ok := any(p).([]float32); ok {
		b := any(g).([]float32)
		return lionMixed32NEON(&a[0], &b[0], &m[0], n, l.Beta1, l.Beta2, 1-l.Beta1, 1-l.Beta2, l.LR, l.WeightDecay)
	}
	a, b := any(p).([]float64), any(g).([]float64)
	return lionMixed64NEON(&a[0], &b[0], &m[0], n, l.Beta1, l.Beta2, 1-l.Beta1, 1-l.Beta2, l.LR, l.WeightDecay)
}
