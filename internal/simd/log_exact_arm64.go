package simd

//go:noescape
func logExactF32NEON(dst, src *float32, n int) (done int)

//go:noescape
func logExactF64NEON(dst, src *float64, n int) (done int)

func logExactPrefix[T float32 | float64](dst, src []T) int {
	if len(src) < 16 {
		return 0
	}
	n := len(src) &^ 1
	switch x := any(src).(type) {
	case []float32:
		return logExactF32NEON(&any(dst).([]float32)[0], &x[0], n)
	case []float64:
		return logExactF64NEON(&any(dst).([]float64)[0], &x[0], n)
	}
	return 0
}
