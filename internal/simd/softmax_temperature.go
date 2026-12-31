package simd

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/fmath"
)

// TemperatureSoftmaxExact writes a probability row with FP64 intermediates.
// Preserve division rounding and the input order of the exponential sum. The
// destination first holds scaled logits and then the shifted exponentials.
func TemperatureSoftmaxExact[T float32 | float64](dst []float64, logits []T, temp float64) {
	sum := TemperatureExpSumExact(dst, logits, temp)
	for i := range logits {
		dst[i] /= sum
	}
}

// TemperatureExpSumExact writes shifted exponentials and returns their
// ordered FP64 sum. A gradient can divide as it consumes each element.
func TemperatureExpSumExact[T float32 | float64](dst []float64, logits []T, temp float64) float64 {
	dst = dst[:len(logits)]
	peak := math.Inf(-1)
	// Only replace division when the reciprocal is exactly representable.
	// Scan the scaled row so overflow and underflow keep their tie rules.
	if runtime.GOARCH == "arm64" && len(logits) >= 128 && exactTemperatureScale(temp) {
		scale := 1 / temp
		for i, z := range logits {
			dst[i] = float64(z) * scale
		}
		peak = fmath.RowMax(dst)
	} else {
		for i, z := range logits {
			v := float64(z) / temp
			dst[i] = v
			if v > peak {
				peak = v
			}
		}
	}
	return ExpSumF64Exact(dst, dst, peak)
}

// 2^-1023 is the smallest binary power with a finite FP64 reciprocal.
func exactTemperatureScale(temp float64) bool {
	frac, _ := math.Frexp(temp)
	return frac == 0.5 && temp >= 0x1p-1023
}
