//go:build bf16resident

package cpu

import "math"

const (
	bf16CheckpointSupported = true
	checkpointBF16Columns   = 8
)

// A finite F32 activation and BF16 weight have an exact float64 product.
// The NEON accumulators keep ascending feature order, matching portable BF16.
//
//go:noescape
func checkpointBF16F64Tile1x8(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16F64Tile2x8(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16F64Tile4x8(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

func (w *residentBF16Weight) matmul(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	const tile = checkpointBF16Columns
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			row := 0
			for ; row+4 <= m; row += 4 {
				checkpointBF16F64Tile4x8(&input[row*k], weights, &dst[row*n+col], k, k, n)
			}
			for ; row+2 <= m; row += 2 {
				checkpointBF16F64Tile2x8(&input[row*k], weights, &dst[row*n+col], k, k, n)
			}
			if row < m {
				checkpointBF16F64Tile1x8(&input[row*k], weights, &dst[row*n+col], k, k, n)
			}
		}
	})
	for _, value := range dst {
		if math.IsNaN(float64(value)) {
			return false
		}
	}
	return true
}
