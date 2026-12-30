package nn

import (
	"sync"

	"github.com/jxsl13/goai/tensor"
)

// Recycle short-lived FP64 storage independently of optimizer state.
// Oversized buffers are discarded. Every borrower overwrites its output,
// except the additive left reduction which explicitly clears the slice.
type f64ScratchPool struct{ pool sync.Pool }

func (b *f64ScratchPool) take(n int) []float64 {
	if n <= 1<<20 {
		if buf, ok := b.pool.Get().([]float64); ok && cap(buf) >= n {
			return buf[:n]
		}
	}
	return make([]float64, n)
}

func (b *f64ScratchPool) put(buf []float64) {
	if cap(buf) <= 1<<20 {
		b.pool.Put(buf)
	}
}

var galoreReduced f64ScratchPool

// Project the gradient directly from the compute dtype between refreshes.
// A strided view can still use the snapshot prepared for the eigensolver.
func galoreReduce(g *tensor.Tensor, snapshot, proj [][]float64, left bool) []float64 {
	m, n := g.Shape()[0], g.Shape()[1]
	if x := flatF32(g); x != nil {
		return galoreReduceDense(x, proj, left, m, n)
	}
	if x := flatF64(g); x != nil {
		return galoreReduceDense(x, proj, left, m, n)
	}
	if snapshot == nil {
		snapshot = matAt(g)
	}
	return galoreProjectDown(snapshot, proj, left)
}

func galoreReduceDense[T float32 | float64](g []T, proj [][]float64, left bool, m, n int) []float64 {
	r := len(proj)
	out := galoreReduced.take(r * max(m, n))
	if galoreAMX(g, out, nil, proj, left, m, n, 0, false) {
		return out
	}
	if left {
		clear(out)
		// Workers own disjoint columns of all reduced rows. Each output
		// accumulates products in the same ascending input order as the dot.
		parStepRows(n, m*n*r, func(lo, hi int) {
			for i := range m {
				row := g[i*n+lo : i*n+hi]
				for a, p := range proj {
					scale := p[i]
					dst := out[a*n+lo : a*n+hi]
					for j, v := range row {
						dst[j] += scale * float64(v)
					}
				}
			}
		})
		return out
	}
	parStepRows(m, m*n*r, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := g[i*n : (i+1)*n]
			dst := out[i*r : (i+1)*r]
			// Four independent accumulators share each gradient load without
			// reassociating any of the dot products.
			a := 0
			for ; a+3 < r; a += 4 {
				p0, p1, p2, p3 := proj[a][:n], proj[a+1][:n], proj[a+2][:n], proj[a+3][:n]
				var s0, s1, s2, s3 float64
				for j, v := range row {
					x := float64(v)
					s0 += x * p0[j]
					s1 += x * p1[j]
					s2 += x * p2[j]
					s3 += x * p3[j]
				}
				dst[a], dst[a+1], dst[a+2], dst[a+3] = s0, s1, s2, s3
			}
			for ; a < r; a++ {
				var sum float64
				p := proj[a][:n]
				for j, v := range row {
					sum += float64(v) * p[j]
				}
				dst[a] = sum
			}
		}
	})
	return out
}

// Apply the expanded update one row at a time. Q-GaLore needs a separate
// FP64 destination until its serial stochastic rounding phase. GaLore can
// write directly to the weight once the entire gradient has been reduced.
func galoreApply(p *tensor.Tensor, next, update []float64, proj [][]float64, left bool, rate float64) {
	m, n := p.Shape()[0], p.Shape()[1]
	if x := flatF32(p); x != nil {
		galoreApplyDense(x, next, update, proj, left, rate, m, n)
		return
	}
	if x := flatF64(p); x != nil {
		galoreApplyDense(x, next, update, proj, left, rate, m, n)
		return
	}
	expanded := galoreProjectUp(update, proj, left, m, n)
	for i, row := range expanded {
		for j, v := range row {
			value := p.AtF64(i, j) - rate*v
			if next != nil {
				next[i*n+j] = value
			} else {
				p.SetF64(value, i, j)
			}
		}
	}
}

func galoreApplyDense[T float32 | float64](p []T, next, update []float64, proj [][]float64, left bool, rate float64, m, n int) {
	r := len(proj)
	if galoreAMX(p, update, next, proj, left, m, n, rate, true) {
		return
	}
	parStepRows(m, m*n*r, func(lo, hi int) {
		row := make([]float64, n)
		for i := lo; i < hi; i++ {
			clear(row)
			for a, vec := range proj {
				var factor float64
				var src []float64
				if left {
					factor = vec[i]
					src = update[a*n : (a+1)*n]
				} else {
					factor = update[i*r+a]
					src = vec[:n]
				}
				for j, v := range src {
					row[j] += factor * v
				}
			}
			galoreStore(p, next, i*n, row, rate)
		}
	})
}

func galoreStore[T float32 | float64](p []T, next []float64, start int, row []float64, rate float64) {
	weight := p[start : start+len(row)]
	if next != nil {
		dst := next[start : start+len(row)]
		for j, v := range row {
			dst[j] = float64(weight[j]) - rate*v
		}
	} else {
		for j, v := range row {
			weight[j] = T(float64(weight[j]) - rate*v)
		}
	}
}
