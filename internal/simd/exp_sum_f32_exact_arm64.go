package simd

func expSumF32ExactPrefix(dst []float64, src []float32, bias float64) (sum float64, done int) {
	if len(src) < 2 {
		return 0, 0
	}
	var out *float64
	if dst != nil {
		out = &dst[0]
	}
	return expSumF32ExactNEON(out, &src[0], len(src)&^1, bias)
}
