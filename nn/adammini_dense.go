package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

type adamMiniUpdate struct {
	a              *AdamMini
	m, v           []float64
	bs             int
	ic1, c2, decay float64
}

// Partition only between blocks, including a possible short final block.
// Narrow adapters have many independent reductions even at 64K elements.
func adamMiniBlocks[T float32 | float64](p, g *tensor.Tensor, dense bool, u adamMiniUpdate) {
	if len(u.m) < 1<<15 || len(u.v) < 2 || parallel.Workers() == 1 {
		adamMiniBand[T](p, g, dense, u, 0, len(u.v))
		return
	}
	parallel.Rows(len(u.v), func(lo, hi int) { adamMiniBand[T](p, g, dense, u, lo, hi) })
}

func adamMiniBand[T float32 | float64](p, g *tensor.Tensor, dense bool, u adamMiniUpdate, first, last int) {
	if dense && u.bs < 128 {
		adamMiniShort[T](p, g, u, first, last)
		return
	}
	if last-first >= 2 {
		first = adamMiniPairs[T](p, g, dense, u, first, last)
	}
	var buf [stepTile]T
	a := u.a
	for b := first; b < last; b++ {
		lo := b * u.bs
		hi := min(lo+u.bs, len(u.m))
		var sum float64
		// Momentum does not depend on the block variance. Read each gradient
		// once and carry the ordered FP64 sum across tile boundaries.
		for start := lo; start < hi; start += stepTile {
			end := min(start+stepTile, hi)
			grad := buf[:end-start]
			if dense {
				grad = loadStepTile(g, start, end, grad)
			} else {
				adamMiniRow(grad, g, b, start-lo)
			}
			moment := u.m[start:end]
			for j, val := range grad {
				gv := float64(val)
				sum += gv * gv
				moment[j] = a.Beta1*moment[j] + (1-a.Beta1)*gv
			}
		}
		iden := u.denominator(b, sum, hi-lo)
		for start := lo; start < hi; start += stepTile {
			end := min(start+stepTile, hi)
			weights := loadStepTile(p, start, end, buf[:end-start])
			moment := u.m[start:end]
			for j, val := range weights {
				weights[j] = T(float64(val)*u.decay - a.LR*(moment[j]*u.ic1)*iden)
			}
			storeStepTile(p, start, end, weights)
		}
	}
}

// Strided gradients reach this path only when each block is a logical row.
func adamMiniRow[T float32 | float64](dst []T, g *tensor.Tensor, row, col int) {
	rs, cs := g.Strides()[0], g.Strides()[1]
	off := g.Offset() + row*rs + col*cs
	n := len(dst)
	switch g.Dtype() {
	case tensor.F32:
		strided.GatherMatrix(dst, g.Storage().F32(), 1, n, n, rs, cs, off)
	case tensor.F64:
		strided.GatherMatrix(dst, g.Storage().F64(), 1, n, n, rs, cs, off)
	default:
		if f, ok := any(dst).([]float32); ok {
			half.WidenMatrix(f, g.Storage().U16(), 1, n, n, rs, cs, off, g.Dtype() == tensor.BF16)
		} else {
			var tmp [stepTile]float32
			half.WidenMatrix(tmp[:], g.Storage().U16(), 1, n, n, rs, cs, off, g.Dtype() == tensor.BF16)
			for j := range dst {
				dst[j] = T(tmp[j])
			}
		}
	}
}

// Group short blocks into a tile so each conversion handles multiple
// blocks, without sharing their second moments or splitting a reduction.
func adamMiniShort[T float32 | float64](p, g *tensor.Tensor, u adamMiniUpdate, first, last int) {
	var params, grads [stepTile]T
	a := u.a
	blocks := stepTile / u.bs
	for start := first; start < last; start += blocks {
		end := min(start+blocks, last)
		lo, hi := start*u.bs, min(end*u.bs, len(u.m))
		weights := loadStepTile(p, lo, hi, params[:hi-lo])
		grad := loadStepTile(g, lo, hi, grads[:hi-lo])
		moment := u.m[lo:hi]
		for b := start; b < end; b++ {
			begin := (b - start) * u.bs
			stop := min(begin+u.bs, len(grad))
			var sum float64
			for i := begin; i < stop; i++ {
				gv := float64(grad[i])
				sum += gv * gv
				moment[i] = a.Beta1*moment[i] + (1-a.Beta1)*gv
			}
			iden := u.denominator(b, sum, stop-begin)
			for i := begin; i < stop; i++ {
				weights[i] = T(float64(weights[i])*u.decay - a.LR*(moment[i]*u.ic1)*iden)
			}
		}
		storeStepTile(p, lo, hi, weights)
	}
}

// Compute one bias-corrected reciprocal per actual block length.
func (u *adamMiniUpdate) denominator(b int, sum float64, count int) float64 {
	a := u.a
	u.v[b] = a.Beta2*u.v[b] + (1-a.Beta2)*(sum/float64(count))
	return 1 / (math.Sqrt(u.v[b]/u.c2) + a.Eps)
}

// Interleave two block reductions to hide the latency of each ordered sum.
// Each block retains its own second moment and original element order.
func adamMiniPairs[T float32 | float64](p, g *tensor.Tensor, dense bool, u adamMiniUpdate, b, last int) int {
	var buf [2 * stepTile]T
	beta, lr := u.a.Beta1, u.a.LR
	bs := u.bs
	last = min(last, len(u.m)/bs)
	for ; b+1 < last; b += 2 {
		lo := b * bs
		var s0, s1 float64
		for offset := 0; offset < bs; offset += stepTile {
			n := min(stepTile, bs-offset)
			start := lo + offset
			g0, g1 := buf[:n], buf[stepTile:stepTile+n]
			if dense {
				g0 = loadStepTile(g, start, start+n, g0)
				g1 = loadStepTile(g, start+bs, start+bs+n, g1)
			} else {
				adamMiniRow(g0, g, b, offset)
				adamMiniRow(g1, g, b+1, offset)
			}
			m0, m1 := u.m[start:start+n], u.m[start+bs:start+bs+n]
			for i := range n {
				x, y := float64(g0[i]), float64(g1[i])
				s0 += x * x
				s1 += y * y
				m0[i] = beta*m0[i] + float64((1-beta)*x)
				m1[i] = beta*m1[i] + float64((1-beta)*y)
			}
		}
		d0, d1 := u.denominator(b, s0, bs), u.denominator(b+1, s1, bs)
		for offset := 0; offset < bs; offset += stepTile {
			n := min(stepTile, bs-offset)
			start := lo + offset
			p0 := loadStepTile(p, start, start+n, buf[:n])
			p1 := loadStepTile(p, start+bs, start+bs+n, buf[stepTile:stepTile+n])
			m0, m1 := u.m[start:start+n], u.m[start+bs:start+bs+n]
			for i := range n {
				p0[i] = T(float64(p0[i])*u.decay - lr*(m0[i]*u.ic1)*d0)
				p1[i] = T(float64(p1[i])*u.decay - lr*(m1[i]*u.ic1)*d1)
			}
			storeStepTile(p, start, start+n, p0)
			storeStepTile(p, start+bs, start+bs+n, p1)
		}
	}
	return b
}
