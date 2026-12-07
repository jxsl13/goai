package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

// matmulRightTransposedF64 uses the rows of the physical right operand
// directly. For short batches, copying all k*n weights into another layout
// can cost more than the multiplication itself. The caller has verified
// that consecutive reduction elements of the right operand have unit stride.
func matmulRightTransposedF64(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m < 1 || m > maxTransposedRows || n < 8 || k < 8 || b.Strides()[1] < k ||
		(m > 64 && (m > k || m > n)) {
		return false
	}
	if m > directTransposedRows {
		packedRightF64(a, b.Storage().F64()[b.Offset():], out.Storage().F64(), m, k, n, b.Strides()[1])
		return true
	}
	if a.Strides()[1] != 1 || a.Strides()[0] < 0 {
		a = matContiguous(a)
	}
	x := a.Storage().F64()[a.Offset():]
	weights := b.Storage().F64()[b.Offset():]
	dst := out.Storage().F64()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	// Each column has its own ascending reduction. Reuse eight weight
	// rows across a pair of left rows without copying the weight matrix.
	parallelWork((n+7)/8, 8*m*k, func(lo, hi int) {
		for panel := lo; panel < hi; panel++ {
			col := 8 * panel
			if col+8 > n {
				for i := range m {
					ar := x[i*lda:][:k]
					for j := col; j < n; j++ {
						br := weights[j*ldb:][:k]
						var sum float64
						for p, v := range ar {
							sum += v * br[p]
						}
						dst[i*n+j] = sum
					}
				}
				continue
			}
			b0, b1 := weights[col*ldb:][:k], weights[(col+1)*ldb:][:k]
			b2, b3 := weights[(col+2)*ldb:][:k], weights[(col+3)*ldb:][:k]
			b4, b5 := weights[(col+4)*ldb:][:k], weights[(col+5)*ldb:][:k]
			b6, b7 := weights[(col+6)*ldb:][:k], weights[(col+7)*ldb:][:k]
			i := 0
			for ; i+1 < m; i += 2 {
				a0, a1 := x[i*lda:][:k], x[(i+1)*lda:][:k]
				if runtime.GOARCH == "amd64" {
					// Eight scalar accumulators leave registers for the
					// operands on amd64. Complete the panel in two passes.
					row0, row1 := dst[i*n+col:][:8], dst[(i+1)*n+col:][:8]
					dotPairF64x4(a0, a1, b0, b1, b2, b3, row0[:4], row1[:4])
					dotPairF64x4(a0, a1, b4, b5, b6, b7, row0[4:], row1[4:])
					continue
				}
				var s00, s01, s02, s03, s04, s05, s06, s07 float64
				var s10, s11, s12, s13, s14, s15, s16, s17 float64
				for p, v := range a0 {
					u := a1[p]
					w0, w1, w2, w3 := b0[p], b1[p], b2[p], b3[p]
					w4, w5, w6, w7 := b4[p], b5[p], b6[p], b7[p]
					s00 += v * w0
					s01 += v * w1
					s02 += v * w2
					s03 += v * w3
					s04 += v * w4
					s05 += v * w5
					s06 += v * w6
					s07 += v * w7
					s10 += u * w0
					s11 += u * w1
					s12 += u * w2
					s13 += u * w3
					s14 += u * w4
					s15 += u * w5
					s16 += u * w6
					s17 += u * w7
				}
				row0, row1 := dst[i*n+col:][:8], dst[(i+1)*n+col:][:8]
				row0[0], row0[1], row0[2], row0[3] = s00, s01, s02, s03
				row0[4], row0[5], row0[6], row0[7] = s04, s05, s06, s07
				row1[0], row1[1], row1[2], row1[3] = s10, s11, s12, s13
				row1[4], row1[5], row1[6], row1[7] = s14, s15, s16, s17
			}
			if i < m {
				var s0, s1, s2, s3, s4, s5, s6, s7 float64
				for p, v := range x[i*lda:][:k] {
					s0 += v * b0[p]
					s1 += v * b1[p]
					s2 += v * b2[p]
					s3 += v * b3[p]
					s4 += v * b4[p]
					s5 += v * b5[p]
					s6 += v * b6[p]
					s7 += v * b7[p]
				}
				r := dst[i*n+col:][:8]
				r[0], r[1], r[2], r[3] = s0, s1, s2, s3
				r[4], r[5], r[6], r[7] = s4, s5, s6, s7
			}
		}
	})
	return true
}

func dotPairF64x4(a0, a1, b0, b1, b2, b3, c0, c1 []float64) {
	var s00, s01, s02, s03, s10, s11, s12, s13 float64
	for p, v := range a0 {
		u := a1[p]
		w0, w1, w2, w3 := b0[p], b1[p], b2[p], b3[p]
		s00 += v * w0
		s01 += v * w1
		s02 += v * w2
		s03 += v * w3
		s10 += u * w0
		s11 += u * w1
		s12 += u * w2
		s13 += u * w3
	}
	c0[0], c0[1], c0[2], c0[3] = s00, s01, s02, s03
	c1[0], c1[1], c1[2], c1[3] = s10, s11, s12, s13
}

func packedRightF64(a *tensor.Tensor, weights, dst []float64, m, k, n, ldb int) {
	// The band kernels consume dense rows. Materialize the smaller left
	// operand when needed, including a non-unit leading dimension.
	a = matContiguous(a)
	x := a.Storage().F64()[a.Offset():][:m*k]
	const width = 8
	parallelWork((n+width-1)/width, width*m*k, func(lo, hi int) {
		scratch := getF64((m + k) * width)
		defer putF64(scratch)
		b, c := (*scratch)[:k*width], (*scratch)[k*width:]
		for panel := lo; panel < hi; panel++ {
			col := width * panel
			cols := min(width, n-col)
			if cols == width {
				b0, b1 := weights[col*ldb:][:k], weights[(col+1)*ldb:][:k]
				b2, b3 := weights[(col+2)*ldb:][:k], weights[(col+3)*ldb:][:k]
				b4, b5 := weights[(col+4)*ldb:][:k], weights[(col+5)*ldb:][:k]
				b6, b7 := weights[(col+6)*ldb:][:k], weights[(col+7)*ldb:][:k]
				for p, v := range b0 {
					row := b[p*width:][:width]
					row[0], row[1], row[2], row[3] = v, b1[p], b2[p], b3[p]
					row[4], row[5], row[6], row[7] = b4[p], b5[p], b6[p], b7[p]
				}
			} else {
				for j := range cols {
					for p, v := range weights[(col+j)*ldb:][:k] {
						b[p*cols+j] = v
					}
				}
			}
			clear(c[:m*cols])
			gemmF64TransposedPanel(x, b, c, m, k, cols)
			for i := range m {
				copy(dst[i*n+col:][:cols], c[i*cols:][:cols])
			}
		}
	})
}
