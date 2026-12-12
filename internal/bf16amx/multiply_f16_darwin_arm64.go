//go:build cgo

package bf16amx

import (
	"sync"
	"unsafe"
)

//go:noescape
func tileF16(activation, weights *uint16, output *float32, k, stride, rows int)

//go:noescape
func packF16Four(dst *uint16, src *float32, k int)

// finiteF32Blocks checks a contiguous output whose size is a multiple of 16.
//
//go:noescape
func finiteF32Blocks(output *float32, count int) bool

func alignF16(values []uint16, n int) []uint16 {
	addr := uintptr(unsafe.Pointer(&values[0]))
	return values[int(-addr&255)/2:][:n]
}

var dequantizedF16Pool = sync.Pool{New: func() any { return new([]uint16) }}

type activationF16Scratch struct {
	packed []uint16
	tail   []float32
}

var activationF16Pool = sync.Pool{New: func() any { return new(activationF16Scratch) }}

// EligibleF16 reports whether a packed half-operand projection fits the AMX kernel.
func EligibleF16(m, n, k int) bool {
	return n%32 == 0 && k%4 == 0 && eligible(m, n, k, 16384)
}

// F16Projection is one output matrix and its weight-panel packer.
type F16Projection struct {
	Output  []float32
	Columns int
	// Pack writes feature-major weights, alternating columns from
	// the lower and upper halves of each 32-column tile.
	Pack func([]uint16, int)
}

// PackedF16Group shares the packed input and schedules all output panels
// together. Activations round to F16, and the AMX tiles accumulate in F32.
func PackedF16Group(input []float32, m, k int, parallel func(int, int, func(int, int)), projections []F16Projection) bool {
	if len(projections) == 0 {
		return false
	}
	const size, group = 32, 4
	const maxRows = 512
	// Keep packed activations within the original eight-mebibyte limit
	// by taking fewer rows per chunk for wider projections.
	const maxElements = 4 << 20
	tiles := 0
	for _, p := range projections {
		if !EligibleF16(m, p.Columns, k) {
			return false
		}
		tiles += p.Columns / size
	}
	rowsPerChunk := maxElements / k / size * size
	rows := min(m, maxRows, rowsPerChunk)
	block := (rows + size - 1) / size * size
	need := block*k + 127
	var local activationF16Scratch
	work := &local
	// Keep at most one mebibyte of packed input in a reusable buffer.
	if need <= 1<<19 {
		pooled := activationF16Pool.Get().(*activationF16Scratch)
		defer activationF16Pool.Put(pooled)
		work = pooled
	}
	if cap(work.packed) < need {
		work.packed = make([]uint16, need)
	}
	a := alignF16(work.packed[:need], block*k)
	var lastGroup []float32
	if remainder := m % group; remainder != 0 {
		if cap(work.tail) < group*k {
			work.tail = make([]float32, group*k)
		}
		lastGroup = work.tail[:group*k]
		copy(lastGroup, input[(m-remainder)*k:m*k])
		clear(lastGroup[remainder*k:])
	}
	for first := 0; first < m; first += block {
		rows := min(block, m-first)
		x := input[first*k:]
		rowTiles := (rows + size - 1) / size
		packRows := func(lo, hi int) {
			for tile := lo; tile < hi; tile++ {
				row := tile * size
				valid := min(size, rows-row)
				if valid < size {
					clear(a[row*k:][:size*k])
				}
				for c := 0; c < valid; c += group {
					source := x[(row+c)*k:]
					if valid-c < group {
						source = lastGroup
					}
					packF16Four(&a[row*k+c], &source[0], k)
				}
			}
		}
		// Each writer owns a complete activation tile, including any padding.
		if rowTiles >= 4 {
			parallel(rowTiles, size*k, packRows)
		} else {
			packRows(0, rowTiles)
		}

		parallel(tiles, rows*k*size, func(lo, hi int) {
			weights := dequantizedF16Pool.Get().(*[]uint16)
			defer dequantizedF16Pool.Put(weights)
			if cap(*weights) < k*size+127 {
				*weights = make([]uint16, k*size+127)
			}
			panel := alignF16((*weights)[:k*size+127], k*size)
			start := 0
			for _, p := range projections {
				end := start + p.Columns/size
				if lo < end && hi > start {
					y := p.Output[first*p.Columns:]
					for tile := max(lo, start); tile < min(hi, end); tile++ {
						column := (tile - start) * size
						p.Pack(panel, column)
						for row := 0; row < rows; row += size {
							tileF16(&a[row*k], &panel[0], &y[row*p.Columns+column], k, p.Columns, min(size, rows-row))
						}
					}
				}
				start = end
			}
		})
	}
	for _, p := range projections {
		output := p.Output[:m*p.Columns]
		if !finiteF32Blocks(&output[0], len(output)) {
			return false
		}
	}
	return true
}
