//go:build !darwin || !arm64

package gguf

func bf16DecodeExactAMX([]float32, []byte, []float32, int, int, int) bool {
	return false
}
