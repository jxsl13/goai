package cpu

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

// matmulRightTransposedF32 avoids copying checkpoint-order weights for one or
// two input rows. The portable kernel uses the same float64 accumulation as
// the dense path and narrows each output once.
func matmulRightTransposedF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m > 2 || n < 8 || k < 8 || a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	// Give each worker a disjoint span of output columns. Four independent
	// sums reuse the input value while preserving ascending reduction order.
	const columns = 16
	parallelWork((n+columns-1)/columns, m*k*columns, func(lo, hi int) {
		end := min(hi*columns, n)
		for i := range m {
			row := x[i*lda:][:k]
			out := dst[i*n:][:n]
			j := lo * columns
			for ; j+3 < end; j += 4 {
				w0, w1 := weights[j*ldb:][:k], weights[(j+1)*ldb:][:k]
				w2, w3 := weights[(j+2)*ldb:][:k], weights[(j+3)*ldb:][:k]
				var d0, d1, d2, d3 float64
				for q, v := range row {
					z := float64(v)
					d0 += z * float64(w0[q])
					d1 += z * float64(w1[q])
					d2 += z * float64(w2[q])
					d3 += z * float64(w3[q])
				}
				out[j], out[j+1], out[j+2], out[j+3] = float32(d0), float32(d1), float32(d2), float32(d3)
			}
			for ; j < end; j++ {
				w := weights[j*ldb:][:k]
				var dot float64
				for q, v := range row {
					dot += float64(v) * float64(w[q])
				}
				out[j] = float32(dot)
			}
		}
	})
	// Use the materialized kernel for NaNs because the operand order of
	// floating-point instructions can change which payload survives.
	for _, v := range dst[:m*n] {
		if math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}
