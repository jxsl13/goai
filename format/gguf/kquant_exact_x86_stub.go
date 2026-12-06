//go:build !amd64

package gguf

func quantDecodeExactX86([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
