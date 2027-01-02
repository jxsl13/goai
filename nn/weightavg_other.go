//go:build !arm64

package nn

func foldPrefix[T float32 | float64](dst []float64, src []T, op weightFold, rate float64) int {
	return 0
}
