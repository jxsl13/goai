//go:build !purego && !race

package linalg

func rotateEight(z []float64, high int, pairs []rotation) bool {
	rotateStrip(&z[(high+1)*8], 8, &pairs[0], len(pairs))
	return true
}

//go:noescape
func rotateStrip(high *float64, stride int, pairs *rotation, count int)

func rankTwoPrefix(row, u, e []float64, a, b float64) int {
	n := len(row) &^ 7
	if n >= 16 {
		rankTwo8(&row[0], &u[0], &e[0], n, a, b)
		return n
	}
	return 0
}

//go:noescape
func rankTwo8(row, u, e *float64, n int, a, b float64)
