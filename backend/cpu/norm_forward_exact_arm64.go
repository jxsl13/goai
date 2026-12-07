package cpu

const normF32ExactNEON = true

//go:noescape
func rmsNormNormalizeExactF32NEON(x, gamma, out *float32, count int, inv float64)

//go:noescape
func layerNormNormalizeExactF32NEON(x, gamma, beta, out *float32, count int, mean, inv float64)

//go:noescape
func normSumF32NEON(x *float32, count int) (sum float64)

//go:noescape
func normSumSqF32NEON(x *float32, count int) (sum float64)

//go:noescape
func normVarSumF32NEON(x *float32, count int, mean float64) (sum float64)

const normExactMinWidth = 64

func rmsNormNormalizeExactPrefix(x, gamma, out []float32, inv float64) int {
	if len(out) < normExactMinWidth {
		return 0
	}
	count := len(out) &^ 3
	rmsNormNormalizeExactF32NEON(&x[0], &gamma[0], &out[0], count, inv)
	return count
}

func layerNormNormalizeExactPrefix(x, gamma, beta, out []float32, mean, inv float64) int {
	if len(out) < normExactMinWidth {
		return 0
	}
	count := len(out) &^ 3
	layerNormNormalizeExactF32NEON(&x[0], &gamma[0], &beta[0], &out[0], count, mean, inv)
	return count
}

func normSumF32Exact(x []float32) (float64, bool) {
	if len(x) < normExactMinWidth || len(x)%4 != 0 {
		return 0, false
	}
	return normSumF32NEON(&x[0], len(x)), true
}

func normSumSqF32Exact(x []float32) (float64, bool) {
	if len(x) < normExactMinWidth || len(x)%4 != 0 {
		return 0, false
	}
	return normSumSqF32NEON(&x[0], len(x)), true
}

func normVarSumF32Exact(x []float32, mean float64) (float64, bool) {
	if len(x) < normExactMinWidth || len(x)%4 != 0 {
		return 0, false
	}
	return normVarSumF32NEON(&x[0], len(x), mean), true
}
