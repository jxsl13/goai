//go:build !darwin || !arm64 || goexperiment.simd

package cpu

func fuseSwiGLUBatch(_, _ []float32) bool { return false }
