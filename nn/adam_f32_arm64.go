package nn

//go:noescape
func adamF32StepNEON(p, grad, m, v *float32, rates *adamF32Coefficients, n int) (done int)

func adamF32VectorPrefix(p, g, m, v []float32, rates *adamF32Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	return adamF32StepNEON(&p[0], &g[0], &m[0], &v[0], rates, len(p)&^3)
}
