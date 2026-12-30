//go:build !purego && !race

package linalg

const luSolveGrain = 16

//go:noescape
func luUpdate4x8(dst, src, weights *float64, stride, count, width int)

// Update four independent rows, then handle partial columns in Go.
func luRows4(m []float64, n, start, end, i int) {
	width := (n - end) &^ 7
	luUpdate4x8(&m[i*n+end], &m[start*n+end], &m[i*n+start], n, end-start, width)
	if end+width < n {
		for row := i; row < i+4; row++ {
			subtractRows(m[row*n+end+width:][:n-end-width], m[start*n+end+width:], m[row*n+start:], n, 1, end-start)
		}
	}
}
