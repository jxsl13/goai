package nn

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func sumHalfSquares(src []uint16, dt tensor.Dtype, sum float64) float64 {
	var buf [stepTile]float32
	for len(src) > 0 {
		n := min(len(src), len(buf))
		if dt == tensor.F16 {
			half.WidenF16Words(buf[:n], src[:n])
		} else {
			half.WidenBF16Words(buf[:n], src[:n])
		}
		sum = sumSqOrderedF32(buf[:n], sum)
		src = src[n:]
	}
	return sum
}

// Gather complete rows together for locality on transposed projections.
// A row wider than the scratch space is processed in consecutive pieces.
func matrixSquares[T uint16 | float32 | float64](g *tensor.Tensor, src []T, sum float64) float64 {
	rows, cols := g.Shape()[0], g.Shape()[1]
	if rows == 0 || cols == 0 {
		return sum
	}
	rs, cs := g.Strides()[0], g.Strides()[1]
	var buf [8192]T
	height := max(1, len(buf)/cols)
	for i := 0; i < rows; i += height {
		h := min(rows-i, height)
		for j := 0; j < cols; j += len(buf) {
			w := min(cols-j, len(buf))
			tile := buf[:h*w]
			gatherClip(tile, src, h, w, rs, cs, g.Offset()+i*rs+j*cs)
			switch x := any(tile).(type) {
			case []float32:
				sum = sumSqOrderedF32(x, sum)
			case []uint16:
				sum = sumHalfSquares(x, g.Dtype(), sum)
			case []float64:
				for _, v := range x {
					sum += v * v
				}
			}
		}
	}
	return sum
}

// The lazy GradFn must read the current view on every call. Use its
// fresh contiguous result as the gather buffer and scale it in place.
func clipMatrix[T uint16 | float32 | float64](g *tensor.Tensor, dst, src []T, scale float64) {
	rows, cols := g.Shape()[0], g.Shape()[1]
	rs, cs := g.Strides()[0], g.Strides()[1]
	parStepRows(rows, g.Numel(), func(lo, hi int) {
		for i := lo; i < hi; i += 16 {
			end := min(i+16, hi)
			tile := dst[i*cols : end*cols]
			gatherClip(tile, src, end-i, cols, rs, cs, g.Offset()+i*rs)
			switch x := any(tile).(type) {
			case []float32:
				scaleClippedGradients(x, x, scale)
			case []float64:
				scaleClippedGradients(x, x, scale)
			case []uint16:
				scaleHalfGradients(x, x, g.Dtype(), scale)
			}
		}
	})
}

// Reading adjacent output rows together amortizes the strided source
// load for a transpose. Keep the general gather for other layouts.
func gatherClip[T uint16 | float32 | float64](dst, src []T, rows, cols, rs, cs, off int) {
	if rs == 1 {
		for rows >= 4 {
			a, b, c, d := dst[:cols], dst[cols:2*cols], dst[2*cols:3*cols], dst[3*cols:4*cols]
			k := off
			for j := range cols {
				x := src[k:][:4]
				a[j], b[j], c[j], d[j] = x[0], x[1], x[2], x[3]
				k += cs
			}
			off += 4
			dst = dst[4*cols:]
			rows -= 4
		}
	}
	if rows > 0 {
		strided.GatherMatrix(dst, src, rows, cols, cols, rs, cs, off)
	}
}
