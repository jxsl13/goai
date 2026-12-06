package gguf

import "sync"

//go:noescape
func packedQuantF64Tile8x4(input *float64, weights *float64, output *float32, k, ldc int)

type dequantizedNEONScratch struct {
	row   []float32
	panel []float64
}

var dequantizedNEONPool = sync.Pool{New: func() any { return new(dequantizedNEONScratch) }}
var dequantizedNEONInputs = sync.Pool{New: func() any { return new([]float64) }}

func quantDecodeExactNEON(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	const columns, rows = 4, 8
	if !nativeLittleEndian || m < 64 || m > 512 || m%rows != 0 || n < 128 || n%columns != 0 || k < 128 || k > 8192 {
		return false
	}
	size := m * k
	var x []float64
	if size <= 1<<19 {
		holder := dequantizedNEONInputs.Get().(*[]float64)
		defer dequantizedNEONInputs.Put(holder)
		if cap(*holder) < size {
			*holder = make([]float64, size)
		}
		x = (*holder)[:size]
	} else {
		x = make([]float64, size)
	}
	qmatmulParallelChunks(m/rows, rows*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			from := tile * rows * k
			src, dst := input[from:][:rows*k], x[from:][:rows*k]
			for feature := range k {
				values := dst[feature*rows:][:rows]
				for row := range rows {
					values[row] = float64(src[row*k+feature])
				}
			}
		}
	})
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := dequantizedNEONPool.Get().(*dequantizedNEONScratch)
		defer dequantizedNEONPool.Put(work)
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
				packedQuantF64Tile8x4(&x[row*k], &panel[0], &output[row*n+column], k, n)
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
