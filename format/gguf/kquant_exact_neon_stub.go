//go:build !arm64

package gguf

func quantDecodeExactNEON([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
