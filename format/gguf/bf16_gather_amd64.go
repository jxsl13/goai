package gguf

import "runtime"

var rawBF16GatherAvailable = runtime.GOOS == "linux" && haveRawBF16Gather()

func haveRawBF16Gather() bool

//go:noescape
func rawBF16GatherTile(input *float64, weights *byte, output *float32, k int)

func bf16DecodeGather(input []float32, weights []byte, output []float32) bool {
	const columns = 8
	k, n := len(input), len(output)
	if !rawBF16GatherAvailable || k < 2 || k > 1<<20 || n < columns {
		return false
	}
	x := make([]float64, k)
	for i, value := range input {
		x[i] = float64(value)
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			rawBF16GatherTile(&x[0], &weights[j*rowBytes], &output[j], k)
			for col := j; col < j+columns; col++ {
				if output[col] != output[col] {
					output[col] = float32(dotBF16Row(input, weights[col*rowBytes:][:rowBytes]))
				}
			}
		}
		for ; j < hi; j++ {
			output[j] = float32(dotBF16Row(input, weights[j*rowBytes:][:rowBytes]))
		}
	})
	return true
}
