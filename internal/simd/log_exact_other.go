//go:build !arm64

package simd

func logExactPrefix[T float32 | float64](_, _ []T) int { return 0 }
