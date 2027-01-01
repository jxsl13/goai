package nn

import "github.com/jxsl13/goai/tensor"

// Carry the global sum through every tile in logical parameter order.
// A subtotal per worker or tensor would change the shared SAM scale.
func samSumSquares[T float32 | float64](g *tensor.Tensor, sum float64) float64 {
	var buf [stepTile]T
	dense, n := g.IsContiguous(), g.Numel()
	for start := 0; start < n; {
		end := min(start+stepTile, n)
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
		if f, ok := any(grad).([]float32); ok {
			sum = sumSqOrderedF32(f, sum)
		} else {
			for _, x := range grad {
				v := float64(x)
				sum += v * v
			}
		}
		start = end
	}
	return sum
}

func samAscend[T float32 | float64](p, g []T, pert []float64, scale float64) {
	for i := samAscendPrefix(p, g, pert, scale); i < len(p); i++ {
		x := p[i]
		e := scale * float64(g[i])
		pert[i] = e
		p[i] = T(float64(x) + e)
	}
}

func samRestore(p *tensor.Tensor, pert []float64, lo, hi int) {
	if x := flatF64(p); x != nil {
		samSubtract(x[lo:hi], pert[lo:hi])
		return
	}
	if x := flatF32(p); x != nil {
		samSubtract(x[lo:hi], pert[lo:hi])
		return
	}
	var buf [stepTile]float32
	for start := lo; start < hi; start += stepTile {
		end := min(start+stepTile, hi)
		x := loadStepTile(p, start, end, buf[:end-start])
		samSubtract(x, pert[start:end])
		storeStepTile(p, start, end, x)
	}
}

func samSubtract[T float32 | float64](p []T, pert []float64) {
	for i := samSubtractPrefix(p, pert); i < len(p); i++ {
		x := p[i]
		p[i] = T(float64(x) - pert[i])
	}
}
