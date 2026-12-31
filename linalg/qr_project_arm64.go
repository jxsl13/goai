//go:build !purego && !race

package linalg

//go:noescape
func qrProject4x8(dst, q, b *float64, m, n, cols, groups int)

func projectFour(dst, q, b []float64, m, n, cols, width int) int {
	end := width &^ 7
	if end != 0 {
		qrProject4x8(&dst[0], &q[0], &b[0], m, n, cols, end/8)
	}
	if end > 0 && end < width {
		// Recompute the last group with a short overlap inside this
		// worker's destination. Each call overwrites the entire group.
		j := width - 8
		qrProject4x8(&dst[j], &q[0], &b[j], m, n, cols, 1)
		return width
	}
	return end
}
