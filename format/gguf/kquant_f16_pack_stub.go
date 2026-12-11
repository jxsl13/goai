//go:build !darwin || !arm64 || !cgo

package gguf

func quantDecodeAMXHalf([]float32, []byte, []float32, QuantType, int, int, int, int) bool {
	return false
}
