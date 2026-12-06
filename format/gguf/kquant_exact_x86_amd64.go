package gguf

import "sync"

//go:noescape
func packedQuantF64Tile16x8(input *float64, weights *float64, output *float32, k, ldc int)

//go:noescape
func packedQuantF64Tile8x4(input *float64, weights *float64, output *float32, k, ldc int)

type dequantizedX86Scratch struct {
	row   []float32
	panel []float64
}

var dequantizedX86Pool = sync.Pool{New: func() any { return new(dequantizedX86Scratch) }}

func quantDecodeExactX86(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	columns, rows := 8, 16
	kernel := packedQuantF64Tile16x8
	if !rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available {
		if !rawBF16AVX2Available {
			return false
		}
		columns, rows = 4, 8
		kernel = packedQuantF64Tile8x4
	}
	if m < 64 || m > 512 || m%rows != 0 || n < 128 || n%columns != 0 || k < 128 || k > 8192 {
		return false
	}
	x, scratch := packNativeF64Input(input, m, k, rows)
	defer scratch.release()
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := dequantizedX86Pool.Get().(*dequantizedX86Scratch)
		defer dequantizedX86Pool.Put(work)
		if cap(work.row) < k {
			work.row = make([]float32, k)
		}
		if cap(work.panel) < k*columns {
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
				kernel(&x[row*k], &panel[0], &output[row*n+column], k, n)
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
