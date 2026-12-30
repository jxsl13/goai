//go:build !arm64 || purego || race

package linalg

func cholVectors(_, _, _ []float64, _, _, _ int) int { return 0 }
func cholDotRows(a, b, c, d, p []float64, n int) (float64, float64, float64, float64) {
	return dot4x4(a, b, c, d, p, n)
}
