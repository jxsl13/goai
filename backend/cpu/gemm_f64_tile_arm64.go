package cpu

import "sync"

// gemmF64Tile4x8Neon accumulates one 4x8 tile into C. The reduction over k is
// ascending and uses one fused FMLA chain per output, matching arm64's scalar
// FMADDD contraction exactly. k must be at least one.
//
//go:noescape
func gemmF64Tile4x8Neon(a, b, c *float64, k, lda, ldb, ldc int)

//go:noescape
func gemmF64ToF32Tile4x8Neon(a, b *float64, out *float32, k, lda, ldb, ldc int)

var f64GemmPackScratch = sync.Pool{New: func() any { b := make([]float64, 0); return &b }}

func getF64GemmPack(n int) *[]float64 {
	bp := f64GemmPackScratch.Get().(*[]float64)
	if cap(*bp) < n {
		*bp = make([]float64, n)
	} else {
		*bp = (*bp)[:n]
	}
	return bp
}

func putF64GemmPack(bp *[]float64) { f64GemmPackScratch.Put(bp) }
