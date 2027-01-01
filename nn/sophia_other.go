//go:build !arm64

package nn

func sophiaPrefix[T float32 | float64](_, _ []T, _, _ []float64, _ *Sophia, _ float64) int { return 0 }
func sophiaEMAPrefix[T float32 | float64](_ []float64, _ []T, _ float64) int               { return 0 }
