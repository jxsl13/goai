package nn

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

func dAdaptDense[T float32 | float64](o *DAdaptAdam, g []T, m, v, s []float64, dlr, sqb2 float64) (float64, float64) {
	return parSumF64x2(len(g), func(lo, hi int) (float64, float64) {
		return dAdaptFold(o, g[lo:hi], m[lo:hi], v[lo:hi], s[lo:hi], dlr, sqb2, 0, 0)
	})
}

// The accessor path continued both global sums across parameters. Carry
// them through each tile without introducing subtotals or reassociation.
func dAdaptTiles[T float32 | float64](o *DAdaptAdam, g *tensor.Tensor, m, v, s []float64, dlr, sqb2, num, den float64) (float64, float64) {
	var buf [stepTile]T
	dense := g.IsContiguous()
	for start := 0; start < len(m); {
		end := min(start+stepTile, len(m))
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
		num, den = dAdaptFold(o, grad, m[start:end], v[start:end], s[start:end], dlr, sqb2, num, den)
		start = end
	}
	return num, den
}

func dAdaptFold[T float32 | float64](o *DAdaptAdam, g []T, m, v, s []float64, dlr, sqb2, num, den float64) (float64, float64) {
	b1, b2, eps := o.Beta1, o.Beta2, o.Eps
	first, accum := (1-b1)*dlr, (1-sqb2)*dlr
	for i, val := range g {
		gv := float64(val)
		// The numerator uses the old variance and gradient sum. The
		// denominator uses the updated sum. Preserve each FP64 rounding.
		num += dlr * gv * s[i] / (math.Sqrt(v[i]) + eps)
		m[i] = b1*m[i] + float64(first*gv)
		v[i] = b2*v[i] + float64((1-b2)*gv*gv)
		s[i] = sqb2*s[i] + float64(accum*gv)
		den += math.Abs(s[i])
	}
	return num, den
}

func dAdaptApply[T float32 | float64](p []T, m, v []float64, wd, eps float64) {
	for i, val := range p {
		p[i] = T(float64(val)*(1-wd) - m[i]/(math.Sqrt(v[i])+eps))
	}
}
