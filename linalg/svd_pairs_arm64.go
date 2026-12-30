//go:build !purego && !race

package linalg

func rotatePairs(a, b []float64, c, s float64) int {
	n := len(a) &^ 7
	if n > 0 {
		rotateJacobi8(&a[0], &b[0], n, c, s)
	}
	return n
}

//go:noescape
func rotateJacobi8(a, b *float64, n int, c, s float64)
