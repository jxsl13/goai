package nn

//go:noescape
func accumF32NEON(dst *float64, src *float32, n int, first bool)

//go:noescape
func accumF64NEON(dst, src *float64, n int, first bool)

//go:noescape
func meanF32NEON(dst *float32, src *float64, n int, scale float64)

func accumPrefix[T float32 | float64](dst []float64, src []T, first bool) int {
	n := len(src) &^ 7
	if n < 64 {
		return 0
	}
	if d, ok := any(src).([]float32); ok {
		accumF32NEON(&dst[0], &d[0], n, first)
	} else {
		d := any(src).([]float64)
		accumF64NEON(&dst[0], &d[0], n, first)
	}
	return n
}

func meanPrefix(dst []float32, src []float64, scale float64) int {
	n := len(src) &^ 7
	if n < 64 {
		return 0
	}
	meanF32NEON(&dst[0], &src[0], n, scale)
	return n
}

//go:noescape
func accumF16NEON(dst *float64, src *uint16, n int, first bool) (ok bool)

//go:noescape
func accumBF16NEON(dst *float64, src *uint16, n int, first bool)

func accumHalfPrefix(dst []float64, src []uint16, bf16, first bool) int {
	n := len(src) &^ 7
	if n < 64 {
		return 0
	}
	if bf16 {
		accumBF16NEON(&dst[0], &src[0], n, first)
	} else if !accumF16NEON(&dst[0], &src[0], n, first) {
		return 0
	}
	return n
}
