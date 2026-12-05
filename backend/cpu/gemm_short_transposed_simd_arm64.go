//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"simd/archsimd"

	"github.com/jxsl13/goai/tensor"
)

func shortProjectionSIMD() bool { return true }

func checkpointBits(x archsimd.Float32x4) archsimd.Uint32x4 { return x.ToBits() }

func checkpointFloat(x archsimd.Uint32x4) archsimd.Float32x4 { return x.BitsToFloat32() }

// matmulBatchedTransposedSIMDF32 packs one 16-column panel per active
// worker and reuses it across the four-row NEON tiles. The reduction
// stays in ascending feature order. Larger panels use the dense path.
func matmulBatchedTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	const columns = 16
	if m < 4 || m > 32 || m%4 != 0 || n < 32 || n%columns != 0 || k < 32 || k > 8192 || k%4 != 0 ||
		a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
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
	// Replay the materialized path so its NaN payload survives.
	for _, v := range dst[:m*n] {
		if math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}

func packCheckpointPanelF32(dst, weights []float32, k, stride int) {
	const columns = 16
	for col := 0; col < columns; col += 4 {
		w0, w1 := weights[col*stride:][:k], weights[(col+1)*stride:][:k]
		w2, w3 := weights[(col+2)*stride:][:k], weights[(col+3)*stride:][:k]
		for p := 0; p < k; p += 4 {
			a, b := checkpointBits(archsimd.LoadFloat32x4(w0[p:])), checkpointBits(archsimd.LoadFloat32x4(w1[p:]))
			c, d := checkpointBits(archsimd.LoadFloat32x4(w2[p:])), checkpointBits(archsimd.LoadFloat32x4(w3[p:]))
			lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
			hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
			tile := dst[p*columns+col:]
			checkpointFloat(lo0.InterleaveLo(lo1)).Store(tile)
			checkpointFloat(lo0.InterleaveHi(lo1)).Store(tile[columns:])
			checkpointFloat(hi0.InterleaveLo(hi1)).Store(tile[2*columns:])
			checkpointFloat(hi0.InterleaveHi(hi1)).Store(tile[3*columns:])
		}
	}
}
