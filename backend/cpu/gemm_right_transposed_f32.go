package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

// compactProjection allows a partial final AMX tile for uneven expert
// batches. Keep very short batches on small weights and limit larger
// projections to the existing 64K-element left panel pool.
func compactProjection(m, k, n int) bool {
	if m < 3 || m > 256 || k < 32 || n < 64 {
		return false
	}
	if m <= 64 {
		return k <= 512 && n <= 512
	}
	padded := (m + 15) &^ 15
	return k <= 1024 && n <= 1024 && padded*k <= 1<<16
}

// matmulRightTransposedF32 avoids copying checkpoint-order weights for short
// batches. The portable kernel uses the same float64 accumulation as
// the dense path and narrows each output once.
func matmulRightTransposedF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m > 8 && (runtime.GOARCH != "arm64" || m > 32) {
		return false
	}
	// Trained comparisons on Linux ARM64 favored the dense kernel above
	// twenty-four rows, or above twelve rows with one worker.
	if runtime.GOOS == "linux" && runtime.GOARCH == "arm64" &&
		(m > 24 || m > 12 && runtime.GOMAXPROCS(0) == 1) {
		return false
	}
	if n < 8 || k < 8 || a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	// With one worker, the dense kernel was faster for large eight-row
	// projections on the Linux ARM64 runner.
	if runtime.GOOS == "linux" && runtime.GOARCH == "arm64" && m == 8 &&
		k*n >= 1<<18 && runtime.GOMAXPROCS(0) == 1 {
		return false
	}
	// A short hidden gradient reduces over vocabulary rather than
	// hidden width. Bound packing memory for this long contraction.
	if m >= 8 && k >= 2048 && n >= 128 && n < 8192 && n%32 == 0 &&
		(m >= 12 || runtime.GOMAXPROCS(0) == 1) && logitGradientAMX(a, b, out, m, k, n) {
		return true
	}
	// Full tiles also handle the frozen projection's input gradient.
	fullTiles := m >= 16 && m%16 == 0 && k >= 32 && k <= 2048 && n >= 64 && n <= 2048
	adapter := m >= 16 && (n == 8 || n == 16)
	if (fullTiles || adapter || m >= 8 && n >= 8192 || compactProjection(m, k, n)) && matmulWidenedF32AMX(a, b, out, m, k, n) {
		return true
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	if !checkpointNarrowF32(x, weights, dst, m, k, n, lda, ldb) {
		portableCheckpointRows(x, weights, dst, m, k, n, lda, ldb)
	}
	// Use the materialized kernel for NaNs because the operand order of
	// floating-point instructions can change which payload survives.
	for _, v := range dst[:m*n] {
		if math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}

func portableCheckpointRows(x, weights, dst []float32, m, k, n, lda, ldb int) {
	// Assign disjoint spans of output columns. Each sum keeps the original
	// feature order, including when two rows share a weight load.
	const columns = 16
	parallelWork((n+columns-1)/columns, m*k*columns, func(lo, hi int) {
		end := min(hi*columns, n)
		i := 0
		if m > 2 {
			// ARM64 has enough floating-point registers to reuse each
			// weight across four rows without spilling accumulators.
			if runtime.GOARCH == "arm64" {
				for ; i+3 < m; i += 4 {
					j := portableCheckpointFourRows(x[i*lda:], weights, dst[i*n:], k, lda, ldb, n, lo*columns, end)
					if j < end {
						for r := i; r < i+4; r += 2 {
							portableCheckpointTwoRows(x[r*lda:][:k], x[(r+1)*lda:][:k], weights,
								dst[r*n:][:n], dst[(r+1)*n:][:n], k, ldb, j, end)
						}
					}
				}
			}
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

// portableCheckpointFourRows returns the first column that did not fit a tile.
func portableCheckpointFourRows(x, weights, dst []float32, k, lda, ldb, n, j, end int) int {
	x0, x1 := x[:k], x[lda:][:k]
	x2, x3 := x[2*lda:][:k], x[3*lda:][:k]
	y0, y1 := dst[:n], dst[n:][:n]
	y2, y3 := dst[2*n:][:n], dst[3*n:][:n]
	for ; j+3 < end; j += 4 {
		w0, w1 := weights[j*ldb:][:k], weights[(j+1)*ldb:][:k]
		w2, w3 := weights[(j+2)*ldb:][:k], weights[(j+3)*ldb:][:k]
		var d00, d01, d02, d03 float64
		var d10, d11, d12, d13 float64
		var d20, d21, d22, d23 float64
		var d30, d31, d32, d33 float64
		for q, v := range x0 {
			z0, z1 := float64(v), float64(x1[q])
			z2, z3 := float64(x2[q]), float64(x3[q])
			b0, b1, b2, b3 := float64(w0[q]), float64(w1[q]), float64(w2[q]), float64(w3[q])
			d00 += z0 * b0
			d01 += z0 * b1
			d02 += z0 * b2
			d03 += z0 * b3
			d10 += z1 * b0
			d11 += z1 * b1
			d12 += z1 * b2
			d13 += z1 * b3
			d20 += z2 * b0
			d21 += z2 * b1
			d22 += z2 * b2
			d23 += z2 * b3
			d30 += z3 * b0
			d31 += z3 * b1
			d32 += z3 * b2
			d33 += z3 * b3
		}
		y0[j], y0[j+1], y0[j+2], y0[j+3] = float32(d00), float32(d01), float32(d02), float32(d03)
		y1[j], y1[j+1], y1[j+2], y1[j+3] = float32(d10), float32(d11), float32(d12), float32(d13)
		y2[j], y2[j+1], y2[j+2], y2[j+3] = float32(d20), float32(d21), float32(d22), float32(d23)
		y3[j], y3[j+1], y3[j+2], y3[j+3] = float32(d30), float32(d31), float32(d32), float32(d33)
	}
	return j
}
