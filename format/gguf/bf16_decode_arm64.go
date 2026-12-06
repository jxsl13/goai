package gguf

import "math"

// directBF16F64Tile1x8 loads four features at a time from eight checkpoint
// rows and accumulates each output in float64 in ascending feature order.
//
//go:noescape
func directBF16F64Tile1x8(x *float32, weights *byte, dst *float32, k int)

func bf16DecodeNative(input []float32, weights []byte, output []float32) bool {
	const columns = 8
	k, n := len(input), len(output)
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			directBF16F64Tile1x8(&input[0], &weights[j*rowBytes], &output[j], k)
			for col := j; col < j+columns; col++ {
				if math.IsNaN(float64(output[col])) {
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
