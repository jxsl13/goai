package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Equal-precision dense tensors already reduce norms in fixed worker
// bands. Fuse both sums into the direction pass using the same partition.
func lambDense[T float32 | float64](l *LAMB, p, g []T, m, v, u []float64, ic1, ic2 float64) (float64, float64) {
	return parSumF64x2(len(p), func(lo, hi int) (float64, float64) {
		return lambDirection(l, p[lo:hi], g[lo:hi], m[lo:hi], v[lo:hi], u[lo:hi], ic1, ic2, 0, 0, true)
	})
}

// Mixed pairs previously used a single ordered reduction. Carry both
// sums across tiles, including partial rows of a transposed gradient.
func lambMixed[T float32 | float64](l *LAMB, p, g *tensor.Tensor, m, v, u []float64, ic1, ic2 float64) (float64, float64) {
	// Separate the parallel moment pass from both serial norms on
	// large tensors. No worker subtotal can change the trust ratio.
	if len(u) >= parStepMinElems && parallel.Workers() > 1 {
		parallel.Rows(len(u), func(lo, hi int) { lambBand[T](l, p, g, m, v, u, ic1, ic2, lo, hi, false) })
		var buf [stepTile]T
		var wn, un float64
		for start := 0; start < len(u); start += stepTile {
			end := min(start+stepTile, len(u))
			weights := loadStepTile(p, start, end, buf[:end-start])
			for i, val := range weights {
				theta := float64(val)
				wn += theta * theta
				ui := u[start+i]
				un += ui * ui
			}
		}
		return wn, un
	}
	return lambBand[T](l, p, g, m, v, u, ic1, ic2, 0, len(u), true)
}

func lambBand[T float32 | float64](l *LAMB, p, g *tensor.Tensor, m, v, u []float64, ic1, ic2 float64, lo, hi int, reduce bool) (float64, float64) {
	var params, grads [stepTile]T
	var wn, un float64
	dense := g.IsContiguous()
	for start := lo; start < hi; {
		end := min(start+stepTile, hi)
		var grad []T
		if dense {
			grad = loadStepTile(g, start, end, grads[:end-start])
		} else {
			cols := g.Shape()[1]
			col := start % cols
			end = min(end, start+(cols-col))
			grad = grads[:end-start]
			loadStepRow(grad, g, start/cols, col)
		}
		weights := loadStepTile(p, start, end, params[:end-start])
		wn, un = lambDirection(l, weights, grad, m[start:end], v[start:end], u[start:end], ic1, ic2, wn, un, reduce)
		start = end
	}
	return wn, un
}

func lambDirection[T float32 | float64](l *LAMB, p, g []T, m, v, u []float64, ic1, ic2, wn, un float64, reduce bool) (float64, float64) {
	b1, b2, eps, wd := l.Beta1, l.Beta2, l.Eps, l.WeightDecay
	for i, val := range g {
		gv := float64(val)
		mi := b1*m[i] + float64((1-b1)*gv)
		vi := b2*v[i] + float64((1-b2)*gv*gv)
		m[i], v[i] = mi, vi
		theta := float64(p[i])
		ui := mi*ic1/(math.Sqrt(vi*ic2)+eps) + wd*theta
		u[i] = ui
		if reduce {
			wn += theta * theta
			un += ui * ui
		}
	}
	return wn, un
}
