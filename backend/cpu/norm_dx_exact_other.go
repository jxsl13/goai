//go:build !arm64

package cpu

func layerNormDxF32ExactPrefix(_, _, _, _ []float32, _, _, _, _ float64) int {
	return 0
}

func tryLayerNormGradSumsF32(_, _, _ []float32, _, _ float64) (float64, float64, bool) {
	return 0, 0, false
}
