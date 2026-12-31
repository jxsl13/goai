package autograd

import (
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// divBroadcastGrad handles one full operand and a contiguous span of
// non-broadcast axes on the other. For [B,T,D] / [1,T,1] the span is T,
// repeated B times with D adjacent elements per divisor.
func divBroadcastGrad(a, b, g, ga, gb *tensor.Tensor) bool {
	if g.Numel() == 0 || a.Dtype() != g.Dtype() || b.Dtype() != g.Dtype() ||
		!a.IsContiguous() || !b.IsContiguous() || !g.IsContiguous() {
		return false
	}
	small := b
	reduceA := !a.Shape().Equal(g.Shape())
	if reduceA {
		if !b.Shape().Equal(g.Shape()) {
			return false
		}
		small = a
	}
	shape := small.Shape()
	off := g.Ndim() - len(shape)
	if off < 0 {
		return false
	}
	inner, span := 1, 1
	for d := len(shape) - 1; d >= 0; d-- {
		n := g.Shape()[d+off]
		if span == 1 && shape[d] == 1 {
			inner *= n
			continue
		}
		if shape[d] != n {
			break
		}
		span *= n
	}
	if span != small.Numel() {
		return false
	}
	switch g.Dtype() {
	case tensor.F32:
		divReduce(a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], g.Storage().F32()[g.Offset():][:g.Numel()], ga.Storage().F32(), gb.Storage().F32(), span, inner, reduceA)
	case tensor.F64:
		divReduce(a.Storage().F64()[a.Offset():], b.Storage().F64()[b.Offset():], g.Storage().F64()[g.Offset():][:g.Numel()], ga.Storage().F64(), gb.Storage().F64(), span, inner, reduceA)
	default:
		return false
	}
	return true
}

// Partition by the reduced gradient's index, preserving row-major order
// within each sum. Like SetF64, round after every contribution.
func divReduce[T float32 | float64](a, b, g, da, db []T, span, inner int, reduceA bool) {
	if len(g) >= 32768 && span > 1 {
		parallel.Rows(span, func(lo, hi int) { divReduceRange(a, b, g, da, db, span, inner, reduceA, lo, hi) })
		return
	}
	divReduceRange(a, b, g, da, db, span, inner, reduceA, 0, span)
}

func divReduceRange[T float32 | float64](a, b, g, da, db []T, span, inner int, reduceA bool, lo, hi int) {
	for base := 0; base < len(g); base += span * inner {
		if inner == 1 {
			for j := lo; j < hi; j++ {
				i := base + j
				ai, bi := i, j
				if reduceA {
					ai, bi = j, i
				}
				av, bv, gv := float64(a[ai]), float64(b[bi]), float64(g[i])
				da[ai] = T(float64(da[ai]) + gv/bv)
				db[bi] = T(float64(db[bi]) - gv*av/(bv*bv))
			}
			continue
		}
		for j := lo; j < hi; j++ {
			start := base + j*inner
			if reduceA {
				av, sum := float64(a[j]), da[j]
				for i := start; i < start+inner; i++ {
					bv, gv := float64(b[i]), float64(g[i])
					sum = T(float64(sum) + gv/bv)
					db[i] = T(0 - gv*av/(bv*bv))
				}
				da[j] = sum
			} else {
				bv, sum := float64(b[j]), db[j]
				for i := start; i < start+inner; i++ {
					gv := float64(g[i])
					da[i] = T(0 + gv/bv)
					sum = T(float64(sum) - gv*float64(a[i])/(bv*bv))
				}
				db[j] = sum
			}
		}
	}
}
