//go:build !arm64

package simd

func ActivationPrefix(dst, src, grad []float32, silu bool) int { return 0 }
