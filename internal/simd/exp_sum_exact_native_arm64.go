//go:build !goexperiment.simd

package simd

import "math"

//go:noescape
func expSumF64ExactNEON(dst, src *float64, length int, bias float64) (sum float64, done int)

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
