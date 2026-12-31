//go:build !goexperiment.simd

package simd

import "math"

// ExpSumF64Exact computes exp(src[i]-bias) and sums in input order with math.Exp precision.
// dst may be nil for a sum only, or it may alias src exactly.
func ExpSumF64Exact(dst, src []float64, bias float64) float64 {
	var out *float64
	if dst != nil {
		dst = dst[:len(src)]
		if len(dst) > 0 {
			out = &dst[0]
		}
	}
	var sum float64
	i := 0
	if len(src) >= 2 {
		sum, i = expSumF64ExactNEON(out, &src[0], len(src)&^1, bias)
	}
	if dst == nil {
		for _, v := range src[i:] {
			sum += math.Exp(v - bias)
		}
		return sum
	}
	for i < len(src) {
		e := math.Exp(src[i] - bias)
		dst[i] = e
		sum += e
		i++
	}
	return sum
}

// TryExpScaledF64Exact writes math.Exp(scale*src[i]) to dst. The source and
// destination may be identical. Shifted overlap and short inputs use the caller's scalar loop.
func TryExpScaledF64Exact(dst, src []float64, scale float64) bool {
	if len(src) < 8 {
		return false
	}
	dst = dst[:len(src)]
	if &dst[0] != &src[0] && overlapF64(dst, src) {
		return false
	}
	done := expScaledF64ExactNEON(&dst[0], &src[0], len(src)&^1, scale)
	for i := done; i < len(src); i++ {
		dst[i] = math.Exp(scale * src[i])
	}
	return true
}

func sigmoidF64ExactPrefix(dst, src []float64) (done int) {
	if len(src) < 8 {
		return 0
	}
	dst = dst[:len(src)]
	if &dst[0] != &src[0] && overlapF64(dst, src) {
		return 0
	}
	return sigmoidF64ExactNEON(&dst[0], &src[0], len(src)&^1)
}

func expSumScaledF32ExactPrefix(src []float32, scale, bias float64) (sum float64, done int) {
	if len(src) < 2 {
		return 0, 0
	}
	return expSumF32ScaledExactNEON(&src[0], len(src)&^1, scale, bias)
}

func roundedF32Prefix(dst, src []float32, bias float32) (float64, int) {
	if len(src) < 2 {
		return 0, 0
	}
	var out *float32
	if dst != nil {
		out = &dst[0]
	}
	return expSumRoundedF32NEON(out, &src[0], len(src)&^1, bias)
}

func softmaxF32Prefix(dst, src []float32, bias float64) (float64, int) {
	if len(src) < 2 {
		return 0, 0
	}
	return expSumSoftmaxF32NEON(&dst[0], &src[0], len(src)&^1, bias)
}
