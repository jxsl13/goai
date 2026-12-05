//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import "simd/archsimd"

func shortProjectionSIMD() bool { return true }

func checkpointBits(x archsimd.Float32x4) archsimd.Uint32x4 { return x.ToBits() }

func checkpointFloat(x archsimd.Uint32x4) archsimd.Float32x4 { return x.BitsToFloat32() }

// matmulBatchedCheckpointF32 packs one 16-column panel per active worker
// and reuses it across the four-row NEON tiles. The reduction stays in
// ascending feature order. Larger panels use the ordinary dense path.
func matmulBatchedCheckpointF32(x, weights, dst []float32, m, k, n, lda, ldb int) bool {
	const columns = 16
	if m%4 != 0 || n%columns != 0 || k > 8192 {
		return false
	}
	parallelWork(n/columns, m*k*columns, func(lo, hi int) {
		buf := getF32Raw(k * columns)
		defer putF32(buf)
		for p := lo; p < hi; p++ {
			col := p * columns
			packCheckpointPanelF32(*buf, weights[col*ldb:], k, ldb)
			for i := 0; i < m; i += 4 {
				gemmF32Tile4x16Neon(&x[i*lda], &(*buf)[0], &dst[i*n+col], k, lda, columns, n)
			}
		}
	})
	return true
}

func packCheckpointPanelF32(dst, weights []float32, k, stride int) {
	const columns = 16
	for col := 0; col < columns; col += 4 {
		w0, w1 := weights[col*stride:][:k], weights[(col+1)*stride:][:k]
		w2, w3 := weights[(col+2)*stride:][:k], weights[(col+3)*stride:][:k]
		for p := 0; p < k; p += 4 {
			a, b, c, d := transposeCheckpointQuadF32(w0[p:], w1[p:], w2[p:], w3[p:])
			tile := dst[p*columns+col:]
			a.Store(tile)
			b.Store(tile[columns:])
			c.Store(tile[2*columns:])
			d.Store(tile[3*columns:])
		}
	}
}
