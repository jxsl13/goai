//go:build !arm64 || goexperiment.simd

package simd

func roundedF32Prefix(dst, src []float32, bias float32) (float64, int) { return 0, 0 }
