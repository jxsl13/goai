//go:build !purego && !race

package linalg

//go:noescape
func cholDots(a, b, c, d, p *float64, n int) (sa, sb, sc, sd float64)

//go:noescape
func cholSub8(dst, src, weights *float64, stride, step, count int)

func cholVectors(dst, src, weights []float64, stride, step, count int) int {
	if count < 8 {
		return 0
	}
	n := len(dst) &^ 7
	for j := 0; j < n; j += 8 {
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
