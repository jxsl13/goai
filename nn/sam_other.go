//go:build !arm64

package nn

func samAscendPrefix[T float32 | float64](p, g []T, pert []float64, scale float64) int { return 0 }
func samSubtractPrefix[T float32 | float64](p []T, pert []float64) int                 { return 0 }
