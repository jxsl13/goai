//go:build arm64 || amd64

package gguf

import (
	"math"
	"sync"
)

type quantTileValue interface {
	float32 | float64
}

type quantTileScratch[T quantTileValue] struct {
	row   []float32
	panel []T
}

type quantTiler[T quantTileValue] struct {
	panels sync.Pool
	inputs sync.Pool
}

func newQuantTiler[T quantTileValue]() *quantTiler[T] {
	return &quantTiler[T]{
		panels: sync.Pool{New: func() any { return new(quantTileScratch[T]) }},
		inputs: sync.Pool{New: func() any { return new([]T) }},
	}
}

var quantF64Tiler = newQuantTiler[float64]()

func packNativeQuantInput[T quantTileValue](dst []T, input []float32, m, k, rows int) {
	// Adjacent packed values belong to the same feature of different rows.
	qmatmulParallelChunks(m/rows, rows*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			from := tile * rows * k
			src, panel := input[from:][:rows*k], dst[from:][:rows*k]
			for feature := range k {
				values := panel[feature*rows:][:rows]
				for row := range rows {
					values[row] = T(src[row*k+feature])
				}
			}
		}
	})
}

func (t *quantTiler[T]) decode(input, output []float32, m, n, k, rows, columns int,
	decode func([]float32, int), kernel func(*T, *T, *float32, int, int), rejectInf bool) bool {
	// Preserve the packed input budget while admitting wider projections.
	const maxPackedInput = 512 * 8192
	if !nativeLittleEndian || m < 64 || m > 512 || m%rows != 0 ||
		n < 128 || n%columns != 0 || k < 128 || k > 16384 || m*k > maxPackedInput {
		return false
	}
	size := m * k
	var x []T
	if size <= 1<<19 {
		holder := t.inputs.Get().(*[]T)
		defer t.inputs.Put(holder)
		if cap(*holder) < size {
			*holder = make([]T, size)
		}
		x = (*holder)[:size]
	} else {
		x = make([]T, size)
	}
	packNativeQuantInput(x, input, m, k, rows)
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		work := t.panels.Get().(*quantTileScratch[T])
		defer t.panels.Put(work)
		if cap(work.row) < k {
			work.row = make([]float32, k)
		}
		if cap(work.panel) < k*columns {
			work.panel = make([]T, k*columns)
		}
		weights, panel := work.row[:k], work.panel[:k*columns]
		for column := lo; column < hi; column += columns {
			for c := range columns {
				decode(weights, column+c)
				for feature, value := range weights {
					panel[feature*columns+c] = T(value)
				}
			}
			for row := 0; row < m; row += rows {
				kernel(&x[row*k], &panel[0], &output[row*n+column], k, n)
			}
		}
	})
	// Preserve the portable fallback's NaN payload selection.
	for _, value := range output[:m*n] {
		if value != value || rejectInf && math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}
