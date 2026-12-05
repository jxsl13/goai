//go:build !(goexperiment.simd && arm64)

package cpu

func vexpRowToF32(dst, src []float32, m float32) float32 {
	copy(dst, src)
	return vexpRowF32(dst, m)
}
