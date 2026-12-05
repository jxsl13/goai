//go:build !(goexperiment.simd && arm64)

package cpu

func layerNormGradColumnsF32(_, _, _, _ []float32, _, _ []float64, _, _, _ int) bool {
	return false
}
