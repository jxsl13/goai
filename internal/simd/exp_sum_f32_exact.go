package simd

import "math"

// ExpSumF32Exact widens Float32 inputs for exp(src[i]-bias) and sums in
// input order. If dst is non-nil, it receives the Float64 exponentials.
func ExpSumF32Exact(dst []float64, src []float32, bias float64) float64 {
	if dst != nil {
		dst = dst[:len(src)]
	}
	sum, done := expSumF32ExactPrefix(dst, src, bias)
	if dst == nil {
		for _, v := range src[done:] {
			sum += math.Exp(float64(v) - bias)
		}
		return sum
	}
	for i := done; i < len(src); i++ {
		e := math.Exp(float64(src[i]) - bias)
		dst[i] = e
		sum += e
	}
	return sum
}

// ExpSumScaledF32Exact sums exp(float64(src[i])*scale-bias) in input order.
func ExpSumScaledF32Exact(src []float32, scale, bias float64) float64 {
	sum, done := expSumScaledF32ExactPrefix(src, scale, bias)
	for _, v := range src[done:] {
		sum += math.Exp(float64(v)*scale - bias)
	}
	return sum
}

// ExpSumRoundedF32 sums exp(src-bias) in input order with both the
// subtraction and the exponential rounded to FP32. An optional destination
// receives those FP32 exponentials for the log-softmax derivative.
func ExpSumRoundedF32(dst, src []float32, bias float32) float64 {
	if dst != nil {
		dst = dst[:len(src)]
	}
	sum, done := roundedF32Prefix(dst, src, bias)
	for i := done; i < len(src); i++ {
		e := float32(math.Exp(float64(src[i] - bias)))
		sum += float64(e)
		if dst != nil {
			dst[i] = e
		}
	}
	return sum
}

// ExpSumSoftmaxF32 stores FP32 exponentials but sums their unrounded
// FP64 values, in order, as required by the default CPU softmax.
func ExpSumSoftmaxF32(dst, src []float32, bias float64) float64 {
	dst = dst[:len(src)]
	sum, done := softmaxF32Prefix(dst, src, bias)
	for i := done; i < len(src); i++ {
		e := math.Exp(float64(src[i]) - bias)
		sum += e
		dst[i] = float32(e)
	}
	return sum
}
