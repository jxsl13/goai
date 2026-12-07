//go:build !arm64

package nn

func adamF32VectorPrefix(_, _, _, _ []float32, _ *adamF32Coefficients) int {
	return 0
}
