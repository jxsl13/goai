//go:build !purego && !race

package linalg

//go:noescape
func bidiagDot8(x, y *float64, n int) float64

//go:noescape
func bidiagAdd8(dst, src *float64, n int, scale float64)

func bidiagDotPrefix(x, y []float64) (int, float64) {
	n := len(x) &^ 7
	if n < 16 {
		return 0, 0
	}
	return n, bidiagDot8(&x[0], &y[0], n)
}

func bidiagAddPrefix(dst, src []float64, scale float64) int {
	n := len(dst) &^ 7
	if n < 16 {
		return 0
	}
	bidiagAdd8(&dst[0], &src[0], n, scale)
	return n
}
