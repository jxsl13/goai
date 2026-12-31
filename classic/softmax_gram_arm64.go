//go:build !purego && !race

package classic

//go:noescape
func weightedGramNEON(dst, x *float64, stride, first, last int, w *[4]float64)

func weightedGram4(dst, x []float64, stride, first, last int, w *[4]float64) {
	weightedGramNEON(&dst[0], &x[0], stride, first, last, w)
}

//go:noescape
func gramPanelNEON(dst, x, weights *float64, stride, count, first, last int)

func gramPanel4(dst, x, weights []float64, stride, first, last int) {
	gramPanelNEON(&dst[0], &x[0], &weights[0], stride, len(weights), first, last)
}
