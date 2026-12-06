//go:build goexperiment.simd && amxhalf

package bf16amx

import (
	"math"
	"simd/archsimd"
	"sync"
	"unsafe"
)

// MinKQuantRows is the smallest prompt sent to the AMX K-quant dispatcher.
const MinKQuantRows = 16

//go:noescape
func tileF16(activation, weights *uint16, output *float32, k int)

//go:noescape
func packF16Four(dst *uint16, src *float32, k int)

func alignF16(values []uint16, n int) []uint16 {
	addr := uintptr(unsafe.Pointer(&values[0]))
	return values[int(-addr&255)/2:][:n]
}

type dequantizedF16Scratch struct {
	weights []uint16
	result  [32*32 + 63]float32
}

var dequantizedF16Pool = sync.Pool{New: func() any { return new(dequantizedF16Scratch) }}

// PackedF16 rounds activations to F16 and accumulates with F32 AMX tiles.
// The pack callback writes the feature-major F16 weight panel.
func PackedF16(input, output []float32, m, n, k int,
	parallel func(int, int, func(int, int)), pack func([]uint16, int)) bool {
	const size, group = 32, 4
	const maxRows, maxWidth = 512, 16384
	// Keep packed activations within the original eight-mebibyte limit
	// by taking fewer rows per chunk for wider projections.
	const maxElements = 4 << 20
	if !available || m < MinKQuantRows || n < 128 || n%size != 0 ||
		k < 128 || k > maxWidth || k%group != 0 {
		return false
	}
	if m < size && int64(m)*int64(n)*int64(k) < 1<<20 {
		return false
	}
	rowsPerChunk := maxElements / k / size * size
	rows := min(m, maxRows, rowsPerChunk)
	block := (rows + size - 1) / size * size
	var lastGroup []float32
	if remainder := m % group; remainder != 0 {
		lastGroup = make([]float32, group*k)
		copy(lastGroup, input[(m-remainder)*k:m*k])
	}
	a := alignF16(make([]uint16, block*k+127), block*k)
	for first := 0; first < m; first += block {
		rows := min(block, m-first)
		x := input[first*k:]
		for row := 0; row < rows; row += size {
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

		y := output[first*n:]
		parallel(n/size, rows*k*size, func(lo, hi int) {
			work := dequantizedF16Pool.Get().(*dequantizedF16Scratch)
			defer dequantizedF16Pool.Put(work)
			if cap(work.weights) < k*size+127 {
				work.weights = make([]uint16, k*size+127)
			}
			panel := alignF16(work.weights[:k*size+127], k*size)
			tile := alignF32(work.result[:], size*size)
			for p := lo; p < hi; p++ {
				column := p * size
				pack(panel, column)

				for row := 0; row < rows; row += size {
					tileF16(&a[row*k], &panel[0], &tile[0], k)
					for r := range min(size, rows-row) {
						dst, src := y[(row+r)*n+column:][:size], tile[r*size:][:size]
						for j := 0; j < 16; j += 4 {
							e, o := archsimd.LoadFloat32x4(src[j:]).ToBits(), archsimd.LoadFloat32x4(src[16+j:]).ToBits()
							e.InterleaveLo(o).BitsToFloat32().Store(dst[2*j:])
							e.InterleaveHi(o).BitsToFloat32().Store(dst[2*j+4:])
						}
					}
				}
			}
		})
	}
	for _, value := range output[:m*n] {
		if value != value || math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}
