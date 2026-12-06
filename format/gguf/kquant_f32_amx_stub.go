//go:build !darwin || !arm64 || !goexperiment.simd

package gguf

func quantDecodeAMXF32([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
