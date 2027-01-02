package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// A finite half product fits exactly in FP64. Keep the contraction in
// ascending feature order, narrowing only after the last contribution.
func halfMatMul(a, b, out *tensor.Tensor, m, k, n int) {
	if halfAMX != nil && halfAMX(a, b, out, m, k, n) {
		return
	}
	halfMatMulPanels(a, b, out, m, k, n)
}

var halfAMX func(a, b, out *tensor.Tensor, m, k, n int) bool

func halfMatMulPanels(a, b, out *tensor.Tensor, m, k, n int) {
	const height, depth = 64, 256
	width := 128
	// A single supervised token contracts a long vocabulary gradient
	// with the transposed head. Split the output across workers without
	// changing the order of the vocabulary reduction.
	if m == 1 && k >= 1024 && n >= 32 && n <= 512 && b.Strides()[0] == 1 && runtime.GOMAXPROCS(0) > 1 {
		width = 16
	}
	cols := 1 + (n-1)/width
	rows := 1 + (m-1)/height
	dst := out.Storage().U16()[:m*n]
	parallelWork(rows*cols, min(height, m)*min(width, n)*k, func(lo, hi int) {
		h, w, d := min(height, m), min(width, n), min(depth, k)
		scratch := getF64Raw(h*d + d*w + h*w)
		defer putF64(scratch)
		left, right, sum := (*scratch)[:h*d], (*scratch)[h*d:h*d+d*w], (*scratch)[h*d+d*w:]
		for tile := lo; tile < hi; tile++ {
			r, c := tile/cols*height, tile%cols*width
			nr, nc := min(height, m-r), min(width, n-c)
			acc := sum[:nr*nc]
			clear(acc)
			for p := 0; p < k; p += depth {
				nk := min(depth, k-p)
				halfPanel(left, a, r, p, nr, nk)
				halfPanel(right, b, p, c, nk, nc)
				halfProductBand(left, right, acc, nr, nk, nc)
			}
			for i := range nr {
				storeHalfProduct(dst[(r+i)*n+c:][:nc], acc[i*nc:][:nc], a, b, r+i, c, k)
			}
		}
	})
}

func halfPanel(dst []float64, x *tensor.Tensor, r, c, rows, cols int) {
	rs, cs := x.Strides()[0], x.Strides()[1]
	src := x.Storage().U16()
	var buf [1024]float32
	if cs == 1 {
		for i := range rows {
			row := src[x.Offset()+(r+i)*rs+c:][:cols]
			if x.Dtype() == tensor.F16 {
				half.WidenF16Words(buf[:cols], row)
			} else {
				half.WidenBF16Words(buf[:cols], row)
			}
			for j, v := range buf[:cols] {
				dst[i*cols+j] = float64(v)
			}
		}
		return
	}
	block := len(buf) / cols
	for i := 0; i < rows; i += block {
		size := min(block, rows-i)
		half.WidenMatrix(buf[:], src, size, cols, cols, rs, cs, x.Offset()+(r+i)*rs+c*cs, x.Dtype() == tensor.BF16)
		for j, v := range buf[:size*cols] {
			dst[i*cols+j] = float64(v)
		}
	}
}

// Scalar replay preserves NaN operand selection for exceptional products.
func storeHalfProduct(dst []uint16, acc []float64, a, b *tensor.Tensor, row, col, k int) {
	var buf [128]float32
	for j, v := range acc {
		if math.IsNaN(v) {
			v = 0
			for p := range k {
				v += a.AtF64(row, p) * b.AtF64(p, col+j)
			}
		}
		buf[j] = float32(v)
	}
	if a.Dtype() == tensor.F16 {
		half.NarrowF16Words(dst, buf[:len(acc)])
	} else {
		half.NarrowBF16Words(dst, buf[:len(acc)])
	}
}
