//go:build !amd64

package gguf

func bf16DecodeLongAVX([]float32, []byte, []float32, int, int, int) bool {
	return false
}
