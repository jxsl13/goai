package spatialpad

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// GridTap is one of the four bilinear corners a grid point reads: the flat
// index Y·W+X into an input plane and its weight. Corners outside the plane
// read zero and have Index -1.
type GridTap struct {
	Index  int
	Weight float64
}

// GridSampleTaps returns the four corners (north-west, north-east, south-west,
// south-east) that grid point (gx, gy) in [-1, 1] reads from an h×w plane,
// with PyTorch's grid_sample semantics for mode="bilinear" and
// padding_mode="zeros". The forward kernels and the gradient share it.
func GridSampleTaps(gx, gy float64, h, w int, alignCorners bool) [4]GridTap {
	var ix, iy float64
	if alignCorners {
		ix = (gx + 1) / 2 * float64(w-1)
		iy = (gy + 1) / 2 * float64(h-1)
	} else {
		ix = ((gx+1)*float64(w) - 1) / 2
		iy = ((gy+1)*float64(h) - 1) / 2
	}
	taps := [4]GridTap{{Index: -1}, {Index: -1}, {Index: -1}, {Index: -1}}
	if math.IsNaN(ix) || math.IsNaN(iy) {
		return taps
	}
	x0, y0 := math.Floor(ix), math.Floor(iy)
	fx, fy := ix-x0, iy-y0
	weights := [4]float64{(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy}
	for i, d := range [4][2]float64{{0, 0}, {1, 0}, {0, 1}, {1, 1}} {
		x, y := x0+d[0], y0+d[1]
		if x >= 0 && x < float64(w) && y >= 0 && y < float64(h) {
			taps[i] = GridTap{Index: int(y)*w + int(x), Weight: weights[i]}
		}
	}
	return taps
}

// GridSample samples x[N,C,H,W] at grid[N,Ho,Wo,2] (x then y, normalized to
// [-1, 1]) into [N,C,Ho,Wo], bilinearly with zero padding, as PyTorch's
// grid_sample. Each output sums its four corners in (NW, NE, SW, SE) order in
// float64 and rounds once.
func GridSample(x, grid *tensor.Tensor, ga backend.GridSampleAttrs, run Runner) (*tensor.Tensor, error) {
	if x.Ndim() != 4 || grid.Ndim() != 4 || grid.Shape()[3] != 2 || grid.Shape()[0] != x.Shape()[0] {
		return nil, fmt.Errorf("grid_sample wants x[N,C,H,W] and grid[N,Ho,Wo,2], got %v and %v", x.Shape(), grid.Shape())
	}
	if x.Dtype() != grid.Dtype() {
		return nil, fmt.Errorf("grid_sample wants matching dtypes, got %v and %v", x.Dtype(), grid.Dtype())
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	ho, wo := grid.Shape()[1], grid.Shape()[2]
	out := tensor.NewOn(x.Device(), x.Dtype(), tensor.Shape{n, c, ho, wo})
	if h == 0 || w == 0 {
		return out, nil // every corner is padding
	}
	xc, gc := x.Contiguous(), grid.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		gridSample(run, xc.Storage().F32()[xc.Offset():], gc.Storage().F32()[gc.Offset():], out.Storage().F32(), n, c, h, w, ho*wo, ga.AlignCorners)
	case tensor.F64:
		gridSample(run, xc.Storage().F64()[xc.Offset():], gc.Storage().F64()[gc.Offset():], out.Storage().F64(), n, c, h, w, ho*wo, ga.AlignCorners)
	default:
		return nil, fmt.Errorf("grid_sample: unsupported dtype %v", x.Dtype())
	}
	return out, nil
}

func gridSample[T float32 | float64](run Runner, x, grid, out []T, n, c, h, w, points int, alignCorners bool) {
	run.run(n*points, 8*c, func(lo, hi int) {
		for item := lo; item < hi; item++ {
			b, p := item/points, item%points
			taps := GridSampleTaps(float64(grid[2*item]), float64(grid[2*item+1]), h, w, alignCorners)
			for ch := range c {
				plane := x[(b*c+ch)*h*w:][:h*w]
				var sum float64
				for _, t := range taps {
					if t.Index >= 0 {
						sum += t.Weight * float64(plane[t.Index])
					}
				}
				out[(b*c+ch)*points+p] = T(sum)
			}
		}
	})
}
