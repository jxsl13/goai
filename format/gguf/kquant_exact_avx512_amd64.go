package gguf

import "sync"

//go:noescape
func packedQuantF64Tile16x8(input *float64, weights *float64, output *float32, k, ldc int)

type dequantizedAVX512Scratch struct {
	row   []float32
	panel []float64
}

var dequantizedAVX512Pool = sync.Pool{New: func() any { return new(dequantizedAVX512Scratch) }}

func quantDecodeExactAVX512(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	const columns, rows = 8, 16
	if (!rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available) ||
		m < 64 || m > 512 || m%rows != 0 || n < 128 || n%columns != 0 || k < 128 || k > 8192 {
		return false
	}
	x, scratch := packAVX512Input(input, m, k)
	defer scratch.release()
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := dequantizedAVX512Pool.Get().(*dequantizedAVX512Scratch)
		defer dequantizedAVX512Pool.Put(work)
		if cap(work.row) < k {
			work.row = make([]float32, k)
			work.panel = make([]float64, k*columns)
		}
		weights, panel := work.row[:k], work.panel[:k*columns]
		for column := lo; column < hi; column += columns {
			for c := range columns {
				decode(weights, column+c)
				for feature, value := range weights {
					panel[feature*columns+c] = float64(value)
				}
			}
			for row := 0; row < m; row += rows {
				packedQuantF64Tile16x8(&x[row*k], &panel[0], &output[row*n+column], k, n)
			}
		}
	})
	for _, value := range output[:m*n] {
		if value != value {
			return false
		}
	}
	return true
}
