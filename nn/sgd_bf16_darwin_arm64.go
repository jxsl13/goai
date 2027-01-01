package nn

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func sgdBF16Weights16(p, grad *uint16, velocity *float64, n int, lr, momentum float64) (done int)

//go:noescape
func sgdBF16Weights32(p *uint16, grad *float32, velocity *float64, n int, lr, momentum float64) (done int)

func (u mixedUpdate) sgdBF16Prefix(p, g *tensor.Tensor, lo, hi int) int {
	n := (hi - lo) &^ 7
	if n < 64 || !half.NativeBF16() {
		return 0
	}
	// Bounded calls outperformed processing a whole worker range
	// in one assembly loop on large parallel momentum updates.
	hi = lo + n
	for base := lo; base < hi; {
		end := min(base+4096, hi)
		done := u.sgdBF16Block(p, g, base, end-base)
		if done < end-base {
			return base - lo + done
		}
		base = end
	}
	return n
}

func (u mixedUpdate) sgdBF16Block(p, g *tensor.Tensor, lo, n int) int {
	var vel *float64
	if u.m != nil {
		vel = &u.m[lo]
	}
	dst := &flatHalf(p)[lo]
	s := u.sgd
	switch g.Dtype() {
	case tensor.BF16:
		return sgdBF16Weights16(dst, &flatHalf(g)[lo], vel, n, s.LR, s.Momentum)
	case tensor.F32:
		return sgdBF16Weights32(dst, &flatF32(g)[lo], vel, n, s.LR, s.Momentum)
	}
	return 0
}
