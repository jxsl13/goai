//go:build !arm64 || !goexperiment.simd

package cpu

func scoreShortMHA(_, _ []float64, _ []float32, _ mhaGeo, _, _, _, _, _, _ int) (float64, bool) {
	return 0, false
}
