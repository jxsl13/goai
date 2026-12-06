//go:build !arm64 && !amd64

package gguf

func quantDecodeExactNative([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
