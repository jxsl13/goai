package simd

//go:noescape
func scaleRowNEON(dst, x, scale *float32, n int)

//go:noescape
func accumulateRowNEON(sums *float64, grad, x *float32, n int)

func scaleRowPrefix(dst, x, scale []float32) int {
	n := len(x) &^ 7
	if n < 32 {
		return 0
	}
	scaleRowNEON(&dst[0], &x[0], &scale[0], n)
	return n
}

func accumulateRowPrefix(sums []float64, g, x []float32) int {
	n := len(g) &^ 7
	if n < 32 {
		return 0
	}
	accumulateRowNEON(&sums[0], &g[0], &x[0], n)
	return n
}
