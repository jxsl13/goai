//go:build !arm64 || purego || race

package linalg

const cholPanelNative = false

func cholVectors(_, _, _ []float64, _, _, _ int) int { return 0 }
func cholDotRows(a, b, c, d, p []float64, n int) (float64, float64, float64, float64) {
	return dot4x4(a, b, c, d, p, n)
}

func cholPanel(l []float64, n, first, end, i int) {
	for j := first; j < end; j++ {
		cholRows(l, n, j, i, i+4, 0)
	}
}

func copyMirror(_, _ []float64, _, _, _, _ int) bool { return false }
