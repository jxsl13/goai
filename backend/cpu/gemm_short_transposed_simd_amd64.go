//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"simd/archsimd"

	"github.com/jxsl13/goai/tensor"
)

func shortProjectionSIMD() bool { return gemmHasFMA }

func checkpointBits(x archsimd.Float32x4) archsimd.Uint32x4 { return x.AsUint32x4() }

func checkpointFloat(x archsimd.Uint32x4) archsimd.Float32x4 { return x.AsFloat32x4() }

// matmulBatchedTransposedSIMDF32 packs one checkpoint panel per worker
// and reuses it across the AVX tiles and remaining rows.
func matmulBatchedTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	const columns = checkpointPanelColumns
	if !gemmHasFMA || m < 3 || m > 512 || n < 32 || n%columns != 0 || k < 32 || k > 8192 || k%4 != 0 ||
		a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	wide := archsimd.X86.AVX512() && m >= 16 && k >= 256
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	// The four-row Go SIMD tile takes contiguous input rows. The
	// six-row assembly kernel accepts the original leading dimension.
	useFourRowTile := m == 4 || m == 5
	if useFourRowTile && lda != k {
		x, lda = a.Contiguous().Storage().F32(), k
	}
	parallelWork(n/columns, m*k*columns, func(lo, hi int) {
		buf := getF32Raw(k * columns)
		defer putF32(buf)
		var fourRows [4 * columns]float32
		for p := lo; p < hi; p++ {
			col := p * columns
			packCheckpointPanelF32(*buf, weights[col*ldb:], k, ldb)
			i := 0
			if useFourRowTile {
				gemmF32BandDirectCols(x, *buf, fourRows[:], 0, 4, k, columns, 0, columns)
				for ; i < 4; i++ {
					copy(dst[i*n+col:][:columns], fourRows[i*columns:][:columns])
				}
			}
			for ; i+6 <= m; i += 6 {
				if wide {
					gemmCheckpointTile6AVX512(x[i*lda:], *buf, dst[i*n+col:], k, lda, n)
				} else {
					gemmF32Tile6x16AVX2(&x[i*lda], &(*buf)[0], &dst[i*n+col], k, lda, columns, n)
				}
			}
			for ; i < m; i++ {
				gemmF32SmallM(x[i*lda:][:k], *buf, dst[i*n+col:][:columns], 0, columns, 1, k, columns)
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

// gemmCheckpointTile6AVX512 computes a six-row tile from one packed
// 16-column checkpoint panel. Each output preserves ascending FMA order.
func gemmCheckpointTile6AVX512(a, panel, out []float32, k, lda, ldc int) {
	a0, a1 := a[:k], a[lda:][:k]
	a2, a3 := a[2*lda:][:k], a[3*lda:][:k]
	a4, a5 := a[4*lda:][:k], a[5*lda:][:k]
	var s0, s1, s2, s3, s4, s5 archsimd.Float32x16
	for p, v := range a0 {
		w := archsimd.LoadFloat32x16(panel[p*checkpointPanelColumns:])
		s0 = archsimd.BroadcastFloat32x16(v).MulAdd(w, s0)
		s1 = archsimd.BroadcastFloat32x16(a1[p]).MulAdd(w, s1)
		s2 = archsimd.BroadcastFloat32x16(a2[p]).MulAdd(w, s2)
		s3 = archsimd.BroadcastFloat32x16(a3[p]).MulAdd(w, s3)
		s4 = archsimd.BroadcastFloat32x16(a4[p]).MulAdd(w, s4)
		s5 = archsimd.BroadcastFloat32x16(a5[p]).MulAdd(w, s5)
	}
	s0.Store(out)
	s1.Store(out[ldc:])
	s2.Store(out[2*ldc:])
	s3.Store(out[3*ldc:])
	s4.Store(out[4*ldc:])
	s5.Store(out[5*ldc:])
}
