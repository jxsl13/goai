//go:build !arm64

package simd

func expSumF32ExactPrefix(_ []float64, _ []float32, _ float64) (float64, int) {
	return 0, 0
}
