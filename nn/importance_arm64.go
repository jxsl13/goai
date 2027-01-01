package nn

//go:noescape
func importanceF32NEON(dst, src *float32, n int, square bool)

//go:noescape
func importanceF64NEON(dst, src *float64, n int, square bool)

func importancePrefix[T float32 | float64](dst, src []T, square bool) int {
	n := len(src) &^ 7
	if n == 0 {
		return 0
	}
	if d, ok := any(dst).([]float32); ok {
		importanceF32NEON(&d[0], &any(src).([]float32)[0], n, square)
	} else {
		importanceF64NEON(&any(dst).([]float64)[0], &any(src).([]float64)[0], n, square)
	}
	return n
}
