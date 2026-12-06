package cpu

import "runtime"

// Set at initialization only on the measured M2 Accelerate configuration.
var mhaBandAccelerate func(a, b, out []float32, rows, inner, stride, columns int) bool
var mhaBandAccelerateView func(a, b, out []float32, rows, inner, columns, lda, ldb, ldc int, transposeA bool) bool

func mhaAcceleratedBand(g mhaGeo) bool {
	return mhaBandAccelerate != nil && runtime.GOMAXPROCS(0) >= 8 && g.causal && g.window == 0 && g.off == 0 && g.slopes == nil &&
		g.dk == 64 && g.sq == g.sk && g.sq >= 512 && g.sq <= 2048 && g.sq%128 == 0
}

func mhaBandProduct(accelerated bool, a, b, out []float32, rows, inner, stride, columns int) {
	if accelerated && mhaBandAccelerate(a, b, out, rows, inner, stride, columns) {
		return
	}
	if columns == stride {
		gemmF32Rows(a, b, out, 0, rows, inner, stride)
	} else {
		gemmF32RowsCols(a, b, out, 0, rows, inner, stride, 0, columns)
	}
}
