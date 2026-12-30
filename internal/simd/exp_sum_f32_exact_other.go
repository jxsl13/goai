//go:build !arm64 || goexperiment.simd

package simd

func expSumF32ExactPrefix(_ []float64, _ []float32, _ float64) (float64, int) {
	return 0, 0
}

func expSumScaledF32ExactPrefix(_ []float32, _, _ float64) (float64, int) {
	return 0, 0
}

func softmaxF32Prefix(_, _ []float32, _ float64) (float64, int) { return 0, 0 }
