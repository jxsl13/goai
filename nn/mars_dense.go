package nn

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

type marsUpdate struct {
	prev                  []float64
	b1, b2, lr, eps       float64
	c1, c2, decay         float64
	factor, scale, radius float64
}

func (r *marsUpdate) prepareClip(g *tensor.Tensor) {
	if g.Dtype() == tensor.F64 {
		r.scale = marsClipScale[float64](g, r.prev, r.factor, r.radius)
	} else {
		r.scale = marsClipScale[float32](g, r.prev, r.factor, r.radius)
	}
}

// The clip norm must follow the original logical element order. Recompute
// the correction in the update pass instead of retaining a full tensor.
func marsClipScale[T float32 | float64](g *tensor.Tensor, prev []float64, factor, radius float64) float64 {
	var buf [stepTile]T
	var ss float64
	dense := g.IsContiguous()
	for start := 0; start < len(prev); {
		end := min(start+stepTile, len(prev))
		var grad []T
		if dense {
			grad = loadStepTile(g, start, end, buf[:end-start])
		} else {
			cols := g.Shape()[1]
			col := start % cols
			end = min(end, start+(cols-col))
			grad = buf[:end-start]
			loadStepRow(grad, g, start/cols, col)
		}
		for i, val := range grad {
			c := float64(val)
			if factor != 0 {
				c += factor * (c - prev[start+i])
			}
			ss += c * c
		}
		start = end
	}
	if norm := math.Sqrt(ss); norm > radius {
		return radius / norm
	}
	return 1
}

func marsTile[T float32 | float64](p, g []T, m, v, prev []float64, r *marsUpdate) {
	done := marsPrefix(p, g, m, v, prev, r)
	if done == len(g) {
		return
	}
	p, g, m, v, prev = p[done:], g[done:], m[done:], v[done:], prev[done:]
	// Keep the common corrected, unclipped loop free of per-element branches.
	if r.factor != 0 && r.scale == 1 {
		b1, b2, lr, decay, factor := r.b1, r.b2, r.lr, r.decay, r.factor
		c1, c2, eps := r.c1, r.c2, r.eps
		for i, val := range g {
			gv := float64(val)
			c := gv + factor*(gv-prev[i])
			mi := math.FMA(b1, m[i], (1-b1)*c)
			vi := math.FMA(b2, v[i], (1-b2)*c*c)
			m[i], v[i], prev[i] = mi, vi, gv
			p[i] = T(float64(p[i])*decay - lr*(mi/c1)/(math.Sqrt(vi/c2)+eps))
		}
		return
	}
	for i, val := range g {
		gv := float64(val)
		c := gv
		if r.factor != 0 {
			c += r.factor * (gv - prev[i])
		}
		if r.scale != 1 {
			c *= r.scale
		}
		mi := math.FMA(r.b1, m[i], (1-r.b1)*c)
		vi := math.FMA(r.b2, v[i], (1-r.b2)*c*c)
		m[i], v[i], prev[i] = mi, vi, gv
		p[i] = T(float64(p[i])*r.decay - r.lr*(mi/r.c1)/(math.Sqrt(vi/r.c2)+r.eps))
	}
}
