//go:build !arm64

package cpu

func gemvPairF64Prefix[T float32 | float64](_, _, _ []T, _, _ []float64, _, _, _, _ int) int {
	return 0
}
