package nn

//go:noescape
func adamF64StepNEON(p, grad, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamF32F64StepNEON(p, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

func adamF64VectorPrefix(p, g, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamF64StepNEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^1)
}

func adamF32F64VectorPrefix(p, g []float32, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamF32F64StepNEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^1)
}

//go:noescape
func adamMixed64NEON(p, grad, m, v *float64, rates *adamF64Coefficients, n int) (done int)

//go:noescape
func adamMixed32NEON(p, grad *float32, m, v *float64, rates *adamF64Coefficients, n int) (done int)

func adamMixed64Prefix(p, g, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamMixed64NEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^1)
}

func adamMixed32Prefix(p, g []float32, m, v []float64, rates *adamF64Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamMixed32NEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^1)
}
