package gguf

import "runtime"

var rawBF16AVX2Available = runtime.GOOS == "linux" && !rawBF16GatherAvailable && haveRawBF16AVX2()

func haveRawBF16AVX2() bool

//go:noescape
func rawBF16AVX2Tile1x4(input *float64, weights *byte, output *float32, k int)

//go:noescape
func rawBF16AVX2Tile4x4(input *float64, weights *byte, output *float32, k, n int)

//go:noescape
func rawBF16AVX2Tile2x4(input *float64, weights *byte, output *float32, k, n int)

//go:noescape
func rawBF16AVX2Tile8x4(input *float64, weights *byte, output *float32, k, n int)

func haveRawBF16ContiguousAVX512() bool

var rawBF16ContiguousAVX512Available = rawBF16AVX2Available && haveRawBF16ContiguousAVX512()

//go:noescape
func rawBF16ContiguousAVX512Tile8x8(input *float64, weights *byte, output *float32, k, n int)

func bf16DecodeAVX2(input []float32, weights []byte, output []float32, m int) bool {
	columns := 4
	k, n := len(input)/m, len(output)/m
	if !rawBF16AVX2Available || k < 4 || k%4 != 0 || n < columns || len(input) <= ((1<<16)-1)/n {
		return false
	}
	tileRows := m
	var kernel func(*float64, *byte, *float32, int, int)
	switch m {
	case 1:
		kernel = func(x *float64, w *byte, dst *float32, k, _ int) {
			rawBF16AVX2Tile1x4(x, w, dst, k)
		}
	case 2:
		kernel = rawBF16AVX2Tile2x4
	case 4:
		kernel = rawBF16AVX2Tile4x4
	case 8, 16, 24, 32, 48, 64:
		tileRows = 8
		kernel = rawBF16AVX2Tile8x4
		if m == 8 && n >= 8 && rawBF16ContiguousAVX512Available {
			columns = 8
			kernel = rawBF16ContiguousAVX512Tile8x8
		}
	default:
		return false
	}
	// A finite F32 value times a BF16 weight is exact in F64. The kernels
	// retain the scalar feature order and share each widened activation.
	x := make([]float64, len(input))
	for i, value := range input {
		x[i] = float64(value)
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		col := lo
		for ; col+columns <= hi; col += columns {
			for r := 0; r < m; r += tileRows {
				kernel(&x[r*k], &weights[col*rowBytes], &output[r*n+col], k, n)
			}
		}
		for ; col < hi; col++ {
			weightRow := weights[col*rowBytes:][:rowBytes]
			for r := range m {
				output[r*n+col] = float32(dotBF16Row(input[r*k:][:k], weightRow))
			}
		}
	})
	for _, value := range output {
		if value != value {
			return false
		}
	}
	return true
}
