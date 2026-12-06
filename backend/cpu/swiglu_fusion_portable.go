//go:build !goexperiment.simd || !arm64

package cpu

func fuseSwiGLUNeonF32(_, _ []float32) bool { return false }
