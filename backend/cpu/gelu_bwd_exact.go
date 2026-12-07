package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/simd"
)

func geluGradF32Exact(dst, x, grad []float32) {
	if runtime.GOARCH == "arm64" && len(dst) >= 128 {
		geluGradF32Batch(dst, x, grad)
		return
	}
	for i, value := range x {
		dst[i] = float32(geluGradF64(float64(value), float64(grad[i])))
	}
}

func geluGradF32Batch(dst, x, grad []float32) {
	// Bound worker scratch while keeping each block's Gaussian factors hot.
	var scratch [256]float64
	central := geluMostlyCentral(x)
	for start := 0; start < len(x); start += len(scratch) {
		end := min(start+len(scratch), len(x))
		values, grads, out := x[start:end], grad[start:end], dst[start:end]
		gaussian := scratch[:len(values)]
		for i, input := range values {
			value := float64(input)
			gaussian[i] = -0.5 * value * value
		}
		expGaussianInPlace(gaussian)
		if central {
			for i, input := range values {
				value := float64(input)
				out[i] = float32(geluGradFromGaussian(value, float64(grads[i]), geluErf(value/math.Sqrt2), gaussian[i]))
			}
			continue
		}
		for i, input := range values {
			value := float64(input)
			out[i] = float32(geluGradFromGaussian(value, float64(grads[i]), math.Erf(value/math.Sqrt2), gaussian[i]))
		}
	}
}

func expGaussianInPlace(gaussian []float64) {
	if !simd.TryExpScaledF64Exact(gaussian, gaussian, 1) {
		for i, value := range gaussian {
			gaussian[i] = math.Exp(value)
		}
	}
}
