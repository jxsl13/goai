//go:build !arm64 || !goexperiment.simd

package cpu

const mhaTrimCausalBackward = false

func mhaExceptionalF32([]float32, bool) bool { return true }
