//go:build !purego && !race

package classic

//go:noescape
func weightedGramNEON(dst, x *float64, stride, first, last int, w *[4]float64)

func weightedGram4(dst, x []float64, stride, first, last int, w *[4]float64) {
	weightedGramNEON(&dst[0], &x[0], stride, first, last, w)
}
