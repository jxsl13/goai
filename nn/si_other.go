//go:build !arm64

package nn

func siPrefix[T float32 | float64](p, g []T, omega, prev []float64) int { return 0 }
