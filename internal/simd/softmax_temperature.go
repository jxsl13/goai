package simd

import "math"

// TemperatureSoftmaxExact writes a probability row with FP64 intermediates.
// Preserve both divisions and the input order of the exponential sum. The
// destination first holds scaled logits and then the shifted exponentials.
func TemperatureSoftmaxExact[T float32 | float64](dst []float64, logits []T, temp float64) {
	dst = dst[:len(logits)]
	peak := math.Inf(-1)
	for i, z := range logits {
		v := float64(z) / temp
		dst[i] = v
		if v > peak {
			peak = v
		}
	}
	sum := ExpSumF64Exact(dst, dst, peak)
	for i := range dst {
		dst[i] /= sum
	}
}
