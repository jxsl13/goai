//go:build arm64 || amd64

package gguf

import "sync"

type quantF64Scratch struct {
	row   []float32
	panel []float64
}

var quantF64Panels = sync.Pool{New: func() any { return new(quantF64Scratch) }}
var quantF64Inputs = sync.Pool{New: func() any { return new([]float64) }}

func packNativeQuantInput[F float32 | float64](dst []F, input []float32, m, k, rows int) {
	// Adjacent packed values belong to the same feature of different rows.
	qmatmulParallelChunks(m/rows, rows*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			from := tile * rows * k
			src, panel := input[from:][:rows*k], dst[from:][:rows*k]
			for feature := range k {
				values := panel[feature*rows:][:rows]
				for row := range rows {
					values[row] = F(src[row*k+feature])
				}
			}
		}
	})
}

func quantDecodeExactTiled(input, output []float32, m, n, k, rows, columns int,
	decode func([]float32, int), kernel func(*float64, *float64, *float32, int, int)) bool {
	if !nativeLittleEndian || m < 64 || m > 512 || m%rows != 0 ||
		n < 128 || n%columns != 0 || k < 128 || k > 8192 {
		return false
	}
	size := m * k
	var x []float64
	if size <= 1<<19 {
		holder := quantF64Inputs.Get().(*[]float64)
		defer quantF64Inputs.Put(holder)
		if cap(*holder) < size {
			*holder = make([]float64, size)
		}
		x = (*holder)[:size]
	} else {
		x = make([]float64, size)
	}
	packNativeQuantInput(x, input, m, k, rows)
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := quantF64Panels.Get().(*quantF64Scratch)
		defer quantF64Panels.Put(work)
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
	// Preserve the portable fallback's NaN payload selection.
	for _, value := range output[:m*n] {
		if value != value {
			return false
		}
	}
	return true
}
