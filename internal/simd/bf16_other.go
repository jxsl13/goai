//go:build !arm64

package simd

func widenBF16Prefix([]float32, []byte) int { return 0 }
