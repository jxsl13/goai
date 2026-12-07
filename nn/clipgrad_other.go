//go:build !arm64

package nn

func sumSqF32VectorPrefix(_ []float32, sum float64) (float64, int) {
	return sum, 0
}

func scaleGradVectorPrefix[T float32 | float64](_, _ []T, _ float64) int {
	return 0
}

func unscaleGradVectorPrefix[T float32 | float64](_ []float32, _ []T, _ float64) (int, bool) {
	return 0, false
}
