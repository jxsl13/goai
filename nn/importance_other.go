//go:build !arm64

package nn

func importancePrefix[T float32 | float64](dst, src []T, square bool) int { return 0 }
