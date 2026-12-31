package cpu

import "math"

const crossEntropyPlainF32NEON = true

//go:noescape
func crossEntropyPlainGradientF32NEON(dst *float32, exp *float64, count int, sum, factor float64, multiply bool)

func tryCrossEntropyPlainGradientF32(dst []float32, exp []float64, target int, sum, divisor, factor float64, multiply bool) bool {
	if len(exp) < 32 || target < 0 || target >= len(exp) || !(sum > 0 && sum <= math.MaxFloat64) {
		return false
	}
	count := len(exp) &^ 7
	crossEntropyPlainGradientF32NEON(&dst[0], &exp[0], count, sum, factor, multiply)
	for i, value := range exp[count:] {
		dst[count+i] = float32((value / sum) / divisor)
	}
	dst[target] = float32((exp[target]/sum - 1) / divisor)
	return true
}
