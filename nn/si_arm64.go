package nn

//go:noescape
func siF32NEON(p, grad *float32, omega, prev *float64, count int)

//go:noescape
func siF64NEON(p, grad, omega, prev *float64, count int)

func siPrefix[T float32 | float64](p, g []T, omega, prev []float64) int {
	n := len(p) &^ 7
	if n == 0 {
		return 0
	}
	if x, ok := any(p).([]float32); ok {
		siF32NEON(&x[0], &any(g).([]float32)[0], &omega[0], &prev[0], n)
	} else {
		siF64NEON(&any(p).([]float64)[0], &any(g).([]float64)[0], &omega[0], &prev[0], n)
	}
	return n
}
