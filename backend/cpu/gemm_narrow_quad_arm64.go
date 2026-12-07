package cpu

import "github.com/jxsl13/goai/tensor"

//go:noescape
func gemmLeftTransposedQuadF32NEON(a, b, out *float32, k, lda, ldb, rows int)

//go:noescape
func gemmLeftTransposedQuadF64NEON(a, b, out *float64, k, lda, ldb, rows int)

func gemmLeftTransposedQuad(a, b, out *tensor.Tensor, m, k int) bool {
	const tile = 8
	if m < 64 || m%tile != 0 || k < 64 || b.Strides()[1] != 1 || b.Strides()[0] < 4 {
		return false
	}
	// Long reductions with fewer Float32 rows favor the paired path
	// in the linear forward-and-backward benchmark.
	if a.Dtype() == tensor.F32 && m < 512 && k > 512 {
		return false
	}
	lda, ldb := a.Strides()[1], b.Strides()[0]
	if a.Dtype() == tensor.F64 {
		x, w, c := a.Storage().F64()[a.Offset():], b.Storage().F64()[b.Offset():], out.Storage().F64()
		parallelWork(m/tile, tile*k*4, func(lo, hi int) {
			gemmLeftTransposedQuadF64NEON(&x[lo*tile], &w[0], &c[lo*tile*4], k, lda, ldb, (hi-lo)*tile)
		})
	} else {
		x, w, c := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
		parallelWork(m/tile, tile*k*4, func(lo, hi int) {
			gemmLeftTransposedQuadF32NEON(&x[lo*tile], &w[0], &c[lo*tile*4], k, lda, ldb, (hi-lo)*tile)
		})
	}
	return true
}
