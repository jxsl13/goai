//go:build !arm64

package nn

func sgdVectorEligible(_ int, _ bool) bool { return false }

func sgdF64VectorPrefix(_, _, _ []float64, _, _ int, _, _ float64) int {
	return 0
}

func sgdF32VectorPrefix(_, _ []float32, _ []float64, _, _ int, _, _ float64) int {
	return 0
}
