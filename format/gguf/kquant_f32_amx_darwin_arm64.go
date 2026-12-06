//go:build goexperiment.simd

package gguf

import "github.com/jxsl13/goai/internal/bf16amx"

func quantDecodeAMXF32(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	return bf16amx.DequantizedF32(input, output, m, n, k, qmatmulParallelChunks, decode)
}
