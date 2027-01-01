//go:build !arm64 || purego || race

package linalg

const absColumnParallelMin = 65536

func nativeAbsColumns[T float32 | float64](data []T, sums []float64, n, stride int) int {
	return 0
}
