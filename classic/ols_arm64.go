//go:build !purego && !race

package classic

//go:noescape
func olsDot8(out *float64, rows *[]float64, coef *float64, groups, width int, bias float64)

func olsPrefix(out []float64, x [][]float64, coef []float64, bias float64) int {
	n, d := len(x)&^7, len(coef)
	if n == 0 || d < 8 {
		return 0
	}
	olsDot8(&out[0], &x[0], &coef[0], n/8, d, bias)
	if d%2 != 0 {
		for i, row := range x[:n] {
			out[i] += coef[d-1] * row[d-1]
		}
	}
	return n
}

//go:noescape
func olsShared(a, b *uint64, groups int) int

func olsIntersection(a, b []uint64) int {
	return olsShared(&a[0], &b[0], len(a)/8)
}

//go:noescape
func olsNonzero(x *float64, indices *[32]uint16, n int) int

func nativeOLSScan(r *olsRow, x []float64) bool {
	if len(x) < 16 {
		return false
	}
	r.count = olsNonzero(&x[0], &r.cols, len(x))
	return true
}
