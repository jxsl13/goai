//go:build !purego

package classic

//go:noescape
func pcaAccumulate4(data, a, b, c, e *float64, stride, first, last int)

func pcaAccumulate(data []float64, stride int, block *[4][pcaTallLimit]float64, first, last int) {
	pcaAccumulate4(&data[first*stride], &block[0][0], &block[1][0], &block[2][0], &block[3][0], stride, first, last)
}
