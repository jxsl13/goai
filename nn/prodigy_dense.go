package nn

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

// prodigyMoments preserves the mixed path's two ordered reductions.
// The displacement dot product starts at zero for each parameter, while
// the L1 denominator continues from the last element of the previous one.
func prodigyMoments[T float32 | float64](o *Prodigy, pi int, p, g *tensor.Tensor, sCoef, den float64) (float64, float64) {
	var params, grads [stepTile]T
	var dot float64
	b1, b2, b3 := o.Beta1, o.Beta2, o.Beta3
	first, second := (1-b1)*o.d, (1-b2)*o.d*o.d
	dense := g.IsContiguous()
	n := p.Numel()
	for start := 0; start < n; {
		end := min(start+stepTile, n)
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
		m, v, s, x0 := o.m[pi][start:end], o.v[pi][start:end], o.s[pi][start:end], o.p0[pi][start:end]
		for i, val := range grad {
			gv := float64(val)
			dot += gv * (x0[i] - float64(weights[i]))
			m[i] = b1*m[i] + float64(first*gv)
			v[i] = b2*v[i] + float64(second*gv*gv)
			s[i] = b3*s[i] + float64(sCoef*gv)
			den += math.Abs(s[i])
		}
		start = end
	}
	return dot, den
}
