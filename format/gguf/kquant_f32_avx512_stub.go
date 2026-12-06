//go:build !amd64 || !goexperiment.simd

package gguf

func quantDecodeAVX512F32([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
