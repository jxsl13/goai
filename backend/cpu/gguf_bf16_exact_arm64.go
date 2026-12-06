//go:build bf16resident

package cpu

import (
	"math"
	"runtime"
)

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

//go:noescape
func checkpointBF16F64WideTile4x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

var residentBF16ExactAMX func(w *residentBF16Weight, input, dst []float32, m int) bool

func (w *residentBF16Weight) matmul(input, dst []float32, m int) bool {
	// Longer Apple Silicon prompts reuse widened activations across the
	// output tiles. The original kernels handle smaller and mixed tails.
	if residentBF16ExactAMX == nil || !residentBF16ExactAMX(w, input, dst, m) {
		if runtime.GOOS == "darwin" && m >= 16 && m <= 32 && m%4 == 0 {
			w.matmulWidened(input, dst, m)
		} else {
			w.matmulF32Input(input, dst, m)
		}
	}
	for _, value := range dst {
		if math.IsNaN(float64(value)) {
			return false
		}
	}
	return true
}

func (w *residentBF16Weight) matmulF32Input(input, dst []float32, m int) {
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
}

//go:noescape
func checkpointBF16F64WideTile6x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

func (w *residentBF16Weight) matmulWidened(input, dst []float32, m int) {
	k, n := w.k, w.n
	const tile = checkpointBF16Columns
	x := make([]float64, m*k)
	for i, value := range input[:m*k] {
		x[i] = float64(value)
	}
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			row := 0
			for ; row+6 <= m; row += 6 {
				checkpointBF16F64WideTile6x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
			}
			if row+4 <= m {
				checkpointBF16F64WideTile4x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
				row += 4
			}
			if row < m {
				checkpointBF16F64Tile2x8(&input[row*k], weights, &dst[row*n+col], k, k, n)
			}
		}
	})
}
