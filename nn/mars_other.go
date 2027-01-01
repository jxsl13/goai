//go:build !arm64

package nn

func marsPrefix[T float32 | float64](_, _ []T, _, _, _ []float64, _ *marsUpdate) int { return 0 }
