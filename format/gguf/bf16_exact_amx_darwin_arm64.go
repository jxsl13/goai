package gguf

import "github.com/jxsl13/goai/internal/bf16amx"

func bf16DecodeExactAMX(input []float32, weights []byte, output []float32, m, n, k int) bool {
	if k%4 != 0 || !bf16amx.Eligible(m, n, k) {
		return false
	}
	bf16amx.Raw(input, weights, output, m, n, k, qmatmulParallelChunks, func(row, column int) float32 {
		return float32(dotBF16Row(input[row*k:][:k], weights[2*column*k:][:2*k]))
	})
	return true
}

func quantDecodeExactAMX(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	return bf16amx.Dequantized(input, output, m, n, k, qmatmulParallelChunks, decode)
}
