package gguf

import "runtime"

var rawBF16AVX2Available = runtime.GOOS == "linux" && !rawBF16GatherAvailable && haveRawBF16AVX2()

func haveRawBF16AVX2() bool

//go:noescape
func rawBF16AVX2Tile1x4(input *float64, weights *byte, output *float32, k int)

//go:noescape
func rawBF16AVX2Tile4x4(input *float64, weights *byte, output *float32, k, n int)

func bf16DecodeAVX2(input []float32, weights []byte, output []float32, m int) bool {
	const columns = 4
	k, n := len(input)/m, len(output)/m
	if !rawBF16AVX2Available || k < 4 || k%4 != 0 || n < columns || len(input)*n < 1<<16 {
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
			if m == 1 {
				rawBF16AVX2Tile1x4(&x[0], &weights[col*rowBytes], &output[col], k)
			} else {
				rawBF16AVX2Tile4x4(&x[0], &weights[col*rowBytes], &output[col], k, n)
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
