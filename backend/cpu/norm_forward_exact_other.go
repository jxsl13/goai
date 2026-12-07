//go:build !arm64

package cpu

const normF32ExactNEON = false
const normExactMinWidth = 64

func rmsNormNormalizeExactPrefix(_, _, _ []float32, _ float64) int {
	return 0
}

func layerNormNormalizeExactPrefix(_, _, _, _ []float32, _, _ float64) int {
	return 0
}

func normSumF32Exact(_ []float32) (float64, bool) {
	return 0, false
}

func normSumSqF32Exact(_ []float32) (float64, bool) {
	return 0, false
}

func normVarSumF32Exact(_ []float32, _ float64) (float64, bool) {
	return 0, false
}
