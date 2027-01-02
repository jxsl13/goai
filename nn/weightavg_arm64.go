package nn

//go:noescape
func foldF32NEON(dst *float64, src *float32, n int, rate, other float64, op weightFold)

//go:noescape
func foldF64NEON(dst, src *float64, n int, rate, other float64, op weightFold)

func foldPrefix[T float32 | float64](dst []float64, src []T, op weightFold, rate float64) int {
	n := len(src) &^ 7
	if n == 0 {
		return 0
	}
	if x, ok := any(src).([]float32); ok {
		foldF32NEON(&dst[0], &x[0], n, rate, 1-rate, op)
	} else {
		foldF64NEON(&dst[0], &any(src).([]float64)[0], n, rate, 1-rate, op)
	}
	return n
}
