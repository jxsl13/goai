//go:build !arm64 || !goexperiment.simd

package cpu

func addBiasBackwardF32Native(_, _ []float32, _, _, _, _ int) bool { return false }
