//go:build goexperiment.simd

package gguf

import (
	"math"
	"sync"
)

//go:noescape
func packedQuantF32Tile16x16(input, weights, output *float32, k, ldc int)

type quantF32Scratch struct {
	row, panel []float32
}

var quantF32Panels = sync.Pool{New: func() any { return new(quantF32Scratch) }}

func quantDecodeAVX512F32(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	const columns, rows = 16, 16
	if (!rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available) || m < 64 || m > 512 ||
		m%rows != 0 || n < 128 || n%columns != 0 || k < 128 || k > 8192 {
		return false
	}
	x := make([]float32, m*k)
	packNativeQuantInput(x, input, m, k, rows)
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := quantF32Panels.Get().(*quantF32Scratch)
		defer quantF32Panels.Put(work)
		if cap(work.row) < k {
			work.row = make([]float32, k)
			work.panel = make([]float32, k*columns)
		}
		weights, panel := work.row[:k], work.panel[:k*columns]
		for column := lo; column < hi; column += columns {
			for c := range columns {
				decode(weights, column+c)
				for feature, value := range weights {
					panel[feature*columns+c] = value
				}
			}
			for row := 0; row < m; row += rows {
				packedQuantF32Tile16x16(&x[row*k], &panel[0], &output[row*n+column], k, n)
			}
		}
	})
	for _, value := range output[:m*n] {
		if value != value || math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}
