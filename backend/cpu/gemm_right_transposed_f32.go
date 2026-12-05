package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

// matmulRightTransposedF32 avoids copying checkpoint-order weights for short
// batches. The portable kernel uses the same float64 accumulation as
// the dense path and narrows each output once.
func matmulRightTransposedF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m > 8 || n < 8 || k < 8 || a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	// With one worker, the dense kernel was faster for large eight-row
	// projections on the Linux ARM64 runner.
	if runtime.GOOS == "linux" && runtime.GOARCH == "arm64" && m == 8 &&
		k*n >= 1<<18 && runtime.GOMAXPROCS(0) == 1 {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	// Assign disjoint spans of output columns. Each sum keeps the original
	// feature order, including when two rows share a weight load.
	const columns = 16
	parallelWork((n+columns-1)/columns, m*k*columns, func(lo, hi int) {
		end := min(hi*columns, n)
		i := 0
		if m > 2 {
			for ; i+1 < m; i += 2 {
				portableCheckpointTwoRows(x[i*lda:][:k], x[(i+1)*lda:][:k], weights,
					dst[i*n:][:n], dst[(i+1)*n:][:n], k, ldb, lo*columns, end)
			}
		}
		for ; i < m; i++ {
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

// portableCheckpointTwoRows converts each checkpoint weight once for both rows.
func portableCheckpointTwoRows(row0, row1, weights, dst0, dst1 []float32, k, ldb, j, end int) {
	for ; j+3 < end; j += 4 {
		w0, w1 := weights[j*ldb:][:k], weights[(j+1)*ldb:][:k]
		w2, w3 := weights[(j+2)*ldb:][:k], weights[(j+3)*ldb:][:k]
		var d00, d01, d02, d03, d10, d11, d12, d13 float64
		for q, x := range row0 {
			z0, z1 := float64(x), float64(row1[q])
			v0, v1, v2, v3 := float64(w0[q]), float64(w1[q]), float64(w2[q]), float64(w3[q])
			d00 += z0 * v0
			d01 += z0 * v1
			d02 += z0 * v2
			d03 += z0 * v3
			d10 += z1 * v0
			d11 += z1 * v1
			d12 += z1 * v2
			d13 += z1 * v3
		}
		dst0[j], dst0[j+1], dst0[j+2], dst0[j+3] = float32(d00), float32(d01), float32(d02), float32(d03)
		dst1[j], dst1[j+1], dst1[j+2], dst1[j+3] = float32(d10), float32(d11), float32(d12), float32(d13)
	}
	for ; j < end; j++ {
		w := weights[j*ldb:][:k]
		var d0, d1 float64
		for q, v := range w {
			y := float64(v)
			d0 += float64(row0[q]) * y
			d1 += float64(row1[q]) * y
		}
		dst0[j], dst1[j] = float32(d0), float32(d1)
	}
}
