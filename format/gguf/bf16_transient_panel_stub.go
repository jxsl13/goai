//go:build !amd64

package gguf

func bf16DecodePackedAVX512([]float32, []byte, []float32, int, int, int) bool {
	return false
}
