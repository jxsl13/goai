package nn

import "github.com/jxsl13/goai/tensor"

func siStepTiles[T float32 | float64](p, g *tensor.Tensor, omega, prev []float64) {
	if p.Numel() < parStepMinElems {
		siRange[T](p, g, omega, prev, 0, p.Numel())
		return
	}
	parStep(p.Numel(), func(lo, hi int) { siRange[T](p, g, omega, prev, lo, hi) })
}

func siRange[T float32 | float64](p, g *tensor.Tensor, omega, prev []float64, lo, hi int) {
	dense := g.IsContiguous()
	var weights, grads [stepTile]T
	for i := lo; i < hi; {
		end := min(i+stepTile, hi)
		var grad []T
		if dense {
			grad = loadStepTile(g, i, end, grads[:end-i])
		} else {
			cols := g.Shape()[1]
			col := i % cols
			if col == 0 && cols <= stepTile/4 && end-i >= cols && g.Dtype() == tensor.F32 {
				if tmp, ok := any(grads[:]).([]float32); ok {
					rows := (end - i) / cols
					end = i + rows*cols
					gatherClip(tmp, g.Storage().F32(), rows, cols, g.Strides()[0], g.Strides()[1], g.Offset()+(i/cols)*g.Strides()[0])
					grad = grads[:end-i]
				}
			}
			if grad == nil {
				end = min(end, i+(cols-col))
				grad = grads[:end-i]
				loadStepRow(grad, g, i/cols, col)
			}
		}
		w := loadStepTile(p, i, end, weights[:end-i])
		siUpdate(w, grad, omega[i:end], prev[i:end])
		i = end
	}
}

func siUpdate[T float32 | float64](p, g []T, omega, prev []float64) {
	for i := siPrefix(p, g, omega, prev); i < len(p); i++ {
		v := p[i]
		cur := float64(v)
		omega[i] += -float64(g[i]) * (cur - prev[i])
		prev[i] = cur
	}
}

func siFinish[T float32 | float64](p []T, bigOmega, omega, prev, ref []float64, xi float64) {
	for i, v := range p {
		cur := float64(v)
		d := cur - ref[i]
		bigOmega[i] += omega[i] / (d*d + xi)
		omega[i] = 0
		prev[i], ref[i] = cur, cur
	}
}
