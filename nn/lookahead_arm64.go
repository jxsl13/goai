package nn

//go:noescape
func lookaheadCaptureNEON(fast *float32, slow *float64, n int)

//go:noescape
func lookahead32NEON(fast *float32, slow *float64, alpha, beta float64, n int) (done int)

//go:noescape
func lookahead64NEON(fast, slow *float64, alpha, beta float64, n int) (done int)

func lookaheadCapturePrefix(fast []float32, slow []float64) int {
	n := min(len(fast), len(slow)) &^ 7
	if n < 64 {
		return 0
	}
	lookaheadCaptureNEON(&fast[0], &slow[0], n)
	return n
}

func lookaheadPrefix[T float32 | float64](fast []T, slow []float64, alpha float64) int {
	n := min(len(fast), len(slow)) &^ 7
	if n < 64 {
		return 0
	}
	if x, ok := any(fast).([]float32); ok {
		return lookahead32NEON(&x[0], &slow[0], alpha, 1-alpha, n)
	}
	x := any(fast).([]float64)
	return lookahead64NEON(&x[0], &slow[0], alpha, 1-alpha, n)
}
