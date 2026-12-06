//go:build !darwin && goexperiment.simd && !bf16resident

package cpu

func (*residentBF16Weight) matmulWide(_, _ []float32, _ int) bool { return false }
