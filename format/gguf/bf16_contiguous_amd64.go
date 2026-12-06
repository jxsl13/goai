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
	if !rawBF16AVX2Available || m < 1 || m > 256 {
		return false
	}
	columns := 4
	k, n := len(input)/m, len(output)/m
	if k < 4 || k%4 != 0 || n < columns || len(input) <= ((1<<16)-1)/n {
		return false
	}
	kernel := rawBF16AVX2Tile8x4
	if m >= 8 && n >= 8 && rawBF16ContiguousAVX512Available {
		columns = 8
		kernel = rawBF16ContiguousAVX512Tile8x8
	}
	// A finite F32 value times a BF16 weight is exact in F64. The kernels
	// retain the scalar feature order and share each widened activation.
	x, scratch := widenRawBF16Input(input)
	defer scratch.release()
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		col := lo
		for ; col+columns <= hi; col += columns {
			w := &weights[col*rowBytes]
			row := 0
			for ; row+8 <= m; row += 8 {
				kernel(&x[row*k], w, &output[row*n+col], k, n)
			}
			for c := col; row < m && c < col+columns; c += 4 {
				tail := row
				weight := &weights[c*rowBytes]
				if tail+4 <= m {
					rawBF16AVX2Tile4x4(&x[tail*k], weight, &output[tail*n+c], k, n)
					tail += 4
				}
				if tail+2 <= m {
					rawBF16AVX2Tile2x4(&x[tail*k], weight, &output[tail*n+c], k, n)
					tail += 2
				}
				if tail < m {
					rawBF16AVX2Tile1x4(&x[tail*k], weight, &output[tail*n+c], k)
				}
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
