//go:build !arm64 || !goexperiment.simd

package simd

import "math"

// ExpSumF64Exact computes exp(src[i]-bias) and sums in input order with math.Exp precision.
// dst may be nil for a sum only, or it may alias src exactly.
func ExpSumF64Exact(dst, src []float64, bias float64) float64 {
	var sum float64
	if dst == nil {
		for _, v := range src {
			sum += math.Exp(v - bias)
		}
		return sum
	}
	dst = dst[:len(src)]
	for i, v := range src {
		e := math.Exp(v - bias)
		dst[i] = e
		sum += e
	}
	return sum
}
