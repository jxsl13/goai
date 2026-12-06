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
	tail  []float32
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
	if remaining := m % rows; remaining != 0 {
		start := (m - remaining) * k
		src, panel := input[start:], dst[start:][:rows*k]
		for feature := range k {
			values := panel[feature*rows:][:rows]
			for row := range remaining {
				values[row] = T(src[row*k+feature])
			}
			clear(values[remaining:])
		}
	}
}

func (t *quantTiler[T]) decode(input, output []float32, m, n, k, rows, columns int,
	decode func([]float32, int), kernel func(*T, *T, *float32, int, int), rejectInf bool) bool {
	if !nativeLittleEndian || m < 16 || n < 128 || n%columns != 0 || k < 128 || k > 16384 ||
		m < 64 && int64(m)*int64(n)*int64(k) < 1<<20 {
		return false
	}
	// Reuse a bounded input buffer across blocks of a long prompt.
	const maxPackedInput = 512 * 8192
	blockRows := min(512, maxPackedInput/k) / rows * rows
	packedRows := (min(m, blockRows) + rows - 1) / rows * rows
	size := packedRows * k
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
	for first := 0; first < m; first += blockRows {
		live := min(blockRows, m-first)
		packNativeQuantInput(x, input[first*k:], live, k, rows)
		t.decodeColumns(x, output[first*n:], live, n, k, rows, columns, decode, kernel)
	}
	// Preserve the portable fallback's NaN payload selection.
	for _, value := range output[:m*n] {
		if value != value || rejectInf && math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}

func (t *quantTiler[T]) decodeColumns(x []T, output []float32, m, n, k, rows, columns int,
	decode func([]float32, int), kernel func(*T, *T, *float32, int, int)) {
	fullRows := m / rows * rows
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
		if fullRows < m && cap(work.tail) < rows*columns {
			work.tail = make([]float32, rows*columns)
		}
		for column := lo; column < hi; column += columns {
			for c := range columns {
				decode(weights, column+c)
				for feature, value := range weights {
					panel[feature*columns+c] = T(value)
				}
			}
			for row := 0; row < fullRows; row += rows {
				kernel(&x[row*k], &panel[0], &output[row*n+column], k, n)
			}
			if fullRows < m {
				kernel(&x[fullRows*k], &panel[0], &work.tail[0], k, columns)
				for row := range m - fullRows {
					start := (fullRows+row)*n + column
					copy(output[start:][:columns], work.tail[row*columns:][:columns])
				}
			}
		}
	})
}
