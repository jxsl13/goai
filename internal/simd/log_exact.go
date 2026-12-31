package simd

import "math"

// LogExact computes T(math.Log(float64(x))) in order. The slices must
// be disjoint or start at the same element. Exceptional inputs and the
// final partial vector use math.Log directly.
func LogExact[T float32 | float64](dst, src []T) {
	dst = dst[:len(src)]
	done := logExactPrefix(dst, src)
	for i := done; i < len(src); i++ {
		dst[i] = T(math.Log(float64(src[i])))
	}
}
