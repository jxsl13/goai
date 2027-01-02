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

func cholTransposeTile(dst, src []float64, n, rows, cols int) {
	for i := range rows {
		for j := range cols {
			dst[j*n+i] = src[i*n+j]
		}
	}
}

// Advance two rows per pass over the shared part of the solution.
func cholForwardBlock(out, l []float64, n, cols, lo, hi int) int {
	if n < 64 || (hi-lo)%4 != 0 {
		return 0
	}
	for i := 0; i+2 <= n; i += 2 {
		x, y := l[i*n:][:i+1], l[(i+1)*n:][:i+2]
		for j := lo; j < hi; j += 4 {
			a, b := out[i*cols+j:][:4], out[(i+1)*cols+j:][:4]
			a0, a1, a2, a3 := a[0], a[1], a[2], a[3]
			b0, b1, b2, b3 := b[0], b[1], b[2], b[3]
			pos := j
			for k := range i {
				v := out[pos:][:4]
				u, w := x[k], y[k]
				a0 -= u * v[0]
				a1 -= u * v[1]
				a2 -= u * v[2]
				a3 -= u * v[3]
				b0 -= w * v[0]
				b1 -= w * v[1]
				b2 -= w * v[2]
				b3 -= w * v[3]
				pos += cols
			}
			a[0], a[1], a[2], a[3] = a0/x[i], a1/x[i], a2/x[i], a3/x[i]
			b[0] = (b0 - y[i]*a[0]) / y[i+1]
			b[1] = (b1 - y[i]*a[1]) / y[i+1]
			b[2] = (b2 - y[i]*a[2]) / y[i+1]
			b[3] = (b3 - y[i]*a[3]) / y[i+1]
		}
	}
	return n &^ 1
}
