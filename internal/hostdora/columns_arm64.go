package hostdora

//go:noescape
func updateNEON(v, base *float32, norms *float64, alpha float64, n int)

//go:noescape
func normalizeNEON(dst, v, m *float32, norms *float64, n int)

//go:noescape
func directionNEON(dst, v, grad *float32, squares, dots, scales *float64, alpha float32, n int)

func updatePrefix(v, base []float32, norms []float64, alpha float64) int {
	n := len(v) &^ 7
	if n < 32 {
		return 0
	}
	_ = base[n-1]
	_ = norms[n-1]
	updateNEON(&v[0], &base[0], &norms[0], alpha, n)
	return n
}

func normalizePrefix(dst, v, m []float32, norms []float64) int {
	n := len(v) &^ 7
	if n < 32 {
		return 0
	}
	_ = dst[n-1]
	_ = m[n-1]
	_ = norms[n-1]
	normalizeNEON(&dst[0], &v[0], &m[0], &norms[0], n)
	return n
}

func directionPrefix(dst, v, g []float32, squares, dots, scales []float64, alpha float32) int {
	n := len(v) &^ 7
	if n < 32 {
		return 0
	}
	_ = dst[n-1]
	_ = g[n-1]
	_ = squares[n-1]
	_ = dots[n-1]
	_ = scales[n-1]
	directionNEON(&dst[0], &v[0], &g[0], &squares[0], &dots[0], &scales[0], alpha, n)
	return n
}
