package spatialpad

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func maxPool3x3NEON(dst, row0, row1, row2 *float32, groups int)

func maxPool3x3F32(run Runner, in, out []float32, input, output tensor.Shape) bool {
	h, w, oh, ow := input[2], input[3], output[2], output[3]
	// Four adjacent stride-two outputs need nine source columns. The
	// deinterleave loads read one extra column, so leave a scalar right edge.
	groups := (w - 3) / 8
	if h < 3 || groups < 1 {
		return false
	}
	negInf := float32(math.Inf(-1))
	run.run(input[0]*input[1], oh*ow*9, func(lo, hi int) {
		for plane := lo; plane < hi; plane++ {
			src := in[plane*h*w : (plane+1)*h*w]
			dst := out[plane*oh*ow : (plane+1)*oh*ow]
			for oy := range oh {
				y := 2*oy - 1
				row := dst[oy*ow : (oy+1)*ow]
				if y < 0 || y+3 > h {
					maxPool3x3ScalarRow(src, row, h, w, y, 0, negInf)
					continue
				}
				maxPool3x3NEON(&row[1], &src[y*w+1], &src[(y+1)*w+1], &src[(y+2)*w+1], groups)
				maxPool3x3ScalarRow(src, row[:1], h, w, y, 0, negInf)
				tail := 1 + 4*groups
				maxPool3x3ScalarRow(src, row[tail:], h, w, y, tail, negInf)
			}
		}
	})
	return true
}

func maxPool3x3ScalarRow(src, out []float32, h, w, y, start int, negInf float32) {
	y0, y1 := max(y, 0), min(y+3, h)
	for i := range out {
		x := 2*(start+i) - 1
		x0, x1 := max(x, 0), min(x+3, w)
		best := negInf
		for iy := y0; iy < y1; iy++ {
			for _, v := range src[iy*w+x0 : iy*w+x1] {
				if v > best {
					best = v
				}
			}
		}
		out[i] = best
	}
}
