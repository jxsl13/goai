package nn

//go:noescape
func adamF32StepNEON(p, grad, m, v *float32, rates *adamF32Coefficients, n int) (done int)

func adamF32VectorPrefix(p, g, m, v []float32, rates *adamF32Coefficients) int {
	if len(p) < 64 {
		return 0
	}
	n := len(p) &^ 15
	for i := 0; i < n; {
		size := min(n-i, 4096)
		done := adamF32StepNEON(&p[i], &g[i], &m[i], &v[i], rates, size)
		i += done
		if done != size {
			return i
		}
	}
	return n
}
