package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/simd"
)

//go:noescape
func adapterAddNEON(dst, base, delta *float32, n int, alpha float64)

//go:noescape
func adapterAddPowerNEON(dst, base, delta *float32, n int, alpha float32)

//go:noescape
func adapterScaleNEON(dst, src *float32, n int, alpha float32)

func adapterAddPrefix(dst, base, delta []float32, alpha float64) int {
	n := min(len(dst), len(base), len(delta)) &^ 7
	// Preserve scalar NaN selection when more than one operand is exceptional.
	if n < 64 || math.IsNaN(alpha) || math.IsInf(alpha, 0) || !simd.AllFiniteF32(delta[:n]) {
		return 0
	}
	// With unit scale or doubling, the product has at most 24
	// significant bits. A single FP32 FMA rounds the sum once, even
	// if the intermediate product alone would overflow FP32.
	if alpha == 1 || alpha == 2 {
		adapterAddPowerNEON(&dst[0], &base[0], &delta[0], n, float32(alpha))
		return n
	}
	adapterAddNEON(&dst[0], &base[0], &delta[0], n, alpha)
	return n
}

func adapterScalePrefix(dst, src []float32, alpha float32) int {
	n := min(len(dst), len(src)) &^ 15
	if n < 64 || alpha != alpha {
		return 0
	}
	adapterScaleNEON(&dst[0], &src[0], n, alpha)
	return n
}
