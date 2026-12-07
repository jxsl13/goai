package nn

import "math"

//go:noescape
func sumSqF32OrderedNEON(grad *float32, count int, initial float64) (sum float64)

//go:noescape
func scaleGradF32NEON(out, grad *float32, count int, scale float64)

//go:noescape
func scaleGradF64NEON(out, grad *float64, count int, scale float64)

func sumSqF32VectorPrefix(grad []float32, initial float64) (float64, int) {
	if len(grad) < 64 {
		return initial, 0
	}
	count := len(grad) &^ 3
	return sumSqF32OrderedNEON(&grad[0], count, initial), count
}

func scaleGradVectorPrefix[T float32 | float64](out, grad []T, scale float64) int {
	if len(grad) < 64 || !(math.Abs(scale) <= math.MaxFloat64) {
		return 0
	}
	count := len(grad) &^ 3
	if g, ok := any(grad).([]float32); ok {
		o := any(out).([]float32)
		scaleGradF32NEON(&o[0], &g[0], count, scale)
	} else {
		g, o := any(grad).([]float64), any(out).([]float64)
		scaleGradF64NEON(&o[0], &g[0], count, scale)
	}
	return count
}

//go:noescape
func unscaleGradF32NEON(out, grad *float32, count int, inv float64) (bad bool)

//go:noescape
func unscaleGradF64NEON(out *float32, grad *float64, count int, inv float64) (bad bool)

func unscaleGradVectorPrefix[T float32 | float64](out []float32, grad []T, inv float64) (int, bool) {
	if len(grad) < 64 || !(math.Abs(inv) <= math.MaxFloat64) {
		return 0, false
	}
	count := len(grad) &^ 3
	if g, ok := any(grad).([]float32); ok {
		return count, unscaleGradF32NEON(&out[0], &g[0], count, inv)
	}
	g := any(grad).([]float64)
	return count, unscaleGradF64NEON(&out[0], &g[0], count, inv)
}
