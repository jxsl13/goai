//go:build !purego && !race

package linalg

const cholPanelNative = true

//go:noescape
func cholDots(a, b, c, d, p *float64, n int) (sa, sb, sc, sd float64)

//go:noescape
func cholSub8(dst, src, weights *float64, stride, step, count int)

//go:noescape
func cholSub16(dst, src, weights *float64, stride, step, count int)

func cholVectors(dst, src, weights []float64, stride, step, count int) int {
	if count < 8 {
		return 0
	}
	n := len(dst) &^ 7
	j := 0
	for ; j+16 <= n; j += 16 {
		cholSub16(&dst[j], &src[j], &weights[0], stride, step, count)
	}
	if j < n {
		cholSub8(&dst[j], &src[j], &weights[0], stride, step, count)
	}
	return n
}

func cholDotRows(a, b, c, d, p []float64, n int) (sa, sb, sc, sd float64) {
	if n < 16 {
		return dot4x4(a, b, c, d, p, n)
	}
	k := n &^ 3
	sa, sb, sc, sd = cholDots(&a[0], &b[0], &c[0], &d[0], &p[0], k)
	for ; k < n; k++ {
		sa += a[k] * p[k]
		sb += b[k] * p[k]
		sc += c[k] * p[k]
		sd += d[k] * p[k]
	}
	return
}

//go:noescape
func cholPanel4(rows, pivot *float64, stride, first, end int)

func cholPanel(l []float64, n, first, end, i int) {
	cholPanel4(&l[i*n], &l[first*n], n, first, end)
}

//go:noescape
func cholMirror(dst, lower, upper *float64, pitch, stride, count int) uint64

func copyMirror(dst, src []float64, pitch, stride, i, j int) bool {
	return cholMirror(&dst[i*pitch+j], &src[i*stride+j], &src[j*stride+i], pitch, stride, cholTile) == 0
}

//go:noescape
func cholForward8(out, factor *float64, n, cols int)

func cholForwardBlock(out, factor []float64, n, cols, lo, hi int) int {
	if n < 64 || (hi-lo)%8 != 0 {
		return 0
	}
	for j := lo; j < hi; j += 8 {
		cholForward8(&out[j], &factor[0], n, cols)
	}
	return n &^ 3
}

func cholTransposeTile(dst, src []float64, n, rows, cols int) {
	luTranspose(dst, src, n, rows, cols)
}
