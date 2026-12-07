package cpu

// Short rows do not amortize the call and setup of the NEON kernels.
const layerNormExactMinWidth = 64

//go:noescape
func layerNormDxF32ExactNEON(up, gamma, x, dst *float32, count int, mean, inv, meanA, meanAX float64)

func layerNormDxF32ExactPrefix(up, gamma, x, dst []float32, mean, inv, meanA, meanAX float64) int {
	if len(dst) < layerNormExactMinWidth {
		return 0
	}
	count := len(dst) &^ 3
	layerNormDxF32ExactNEON(&up[0], &gamma[0], &x[0], &dst[0], count, mean, inv, meanA, meanAX)
	return count
}

//go:noescape
func layerNormGradSumsF32NEON(up, gamma, x *float32, count int, mean, inv float64) (sumA, sumAX float64)

func tryLayerNormGradSumsF32(up, gamma, x []float32, mean, inv float64) (float64, float64, bool) {
	n := len(up)
	if n < layerNormExactMinWidth || n%4 != 0 || len(gamma) < n || len(x) < n {
		return 0, 0, false
	}
	a, ax := layerNormGradSumsF32NEON(&up[0], &gamma[0], &x[0], n, mean, inv)
	return a, ax, true
}
