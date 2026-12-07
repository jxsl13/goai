//go:build !arm64

package cpu

const crossEntropyPlainF32NEON = false

func tryCrossEntropyPlainGradientF32(_ []float32, _ []float64, _ int, _, _ float64) bool {
	return false
}
