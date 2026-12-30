//go:build !arm64

package nn

func adamF64VectorPrefix(_, _, _, _ []float64, _ *adamF64Coefficients) int {
	return 0
}

func adamF32F64VectorPrefix(_, _ []float32, _, _ []float64, _ *adamF64Coefficients) int {
	return 0
}

func adamMixed64Prefix(_, _, _, _ []float64, _ *adamF64Coefficients) int {
	return 0
}

func adamMixed32Prefix(_, _ []float32, _, _ []float64, _ *adamF64Coefficients) int {
	return 0
}
