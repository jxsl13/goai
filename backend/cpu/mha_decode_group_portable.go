//go:build !goexperiment.simd || (!arm64 && !amd64)

package cpu

func groupedDecodeF32(_, _, _, _ []float32, _ mhaGeo) bool { return false }
