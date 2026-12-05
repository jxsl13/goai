//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"simd/archsimd"

	"github.com/jxsl13/goai/tensor"
)

var gemmHasAVX512 = archsimd.X86.AVX512()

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
	useAVX512 := m >= 32 && k >= 512 && n >= 512 && n%32 == 0 && gemmHasAVX512
	// At long lengths, the narrower kernels rely on vocabulary width
	// to amortize packing. The AVX-512 tile also serves narrower panels.
	if m > 128 && !useAVX512 && (n < 8192 || k < 512) {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	// The four-row Go SIMD tile takes contiguous input rows. The
	// six-row assembly kernel accepts the original leading dimension.
	useFourRowTile := m == 4 || m == 5
	if useFourRowTile && lda != k {
		x, lda = a.Contiguous().Storage().F32(), k
	}
	if useAVX512 && n%64 == 0 {
		gemmCheckpointWideAVX512(x, weights, dst, m, k, n, lda, ldb)
	} else if useAVX512 {
		gemmCheckpointPanelsAVX512(x, weights, dst, m, k, n, lda, ldb)
	} else {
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
					gemmF32Tile6x16AVX2(&x[i*lda], &(*buf)[0], &dst[i*n+col], k, lda, columns, n)
				}
				for ; i < m; i++ {
					gemmF32SmallM(x[i*lda:][:k], *buf, dst[i*n+col:][:columns], 0, columns, 1, k, columns)
				}
			}
		})
	}

	// Replay the materialized path so its NaN payload survives.
	for _, v := range dst[:m*n] {
		if math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}

//go:noescape
func gemmCheckpointTile6x32AVX512(a, panel, out *float32, k, lda, ldc int)

//go:noescape
func gemmCheckpointTile12x32AVX512(a, panel, out *float32, k, lda, ldc int)

func gemmCheckpointPanelsAVX512(x, weights, dst []float32, m, k, n, lda, ldb int) {
	const columns = checkpointPanelColumns
	const width = 2 * columns
	parallelWork(n/width, m*k*width, func(lo, hi int) {
		scratch := getF32Raw(k * width)
		defer putF32(scratch)
		first, second := (*scratch)[:k*columns], (*scratch)[k*columns:]
		for panel := lo; panel < hi; panel++ {
			col := panel * width
			packCheckpointPanelF32(first, weights[col*ldb:], k, ldb)
			packCheckpointPanelF32(second, weights[(col+columns)*ldb:], k, ldb)
			i := 0
			for ; i+12 <= m; i += 12 {
				gemmCheckpointTile12x32AVX512(&x[i*lda], &first[0], &dst[i*n+col], k, lda, n)
			}
			for ; i+6 <= m; i += 6 {
				gemmCheckpointTile6x32AVX512(&x[i*lda], &first[0], &dst[i*n+col], k, lda, n)
			}
			for ; i < m; i++ {
				row := x[i*lda:][:k]
				out := dst[i*n+col:][:width]
				gemmF32SmallM(row, first, out[:columns], 0, columns, 1, k, columns)
				gemmF32SmallM(row, second, out[columns:], 0, columns, 1, k, columns)
			}
		}
	})
}

//go:noescape
func gemmCheckpointTile6x64AVX512(a, panel, out *float32, k, lda, ldc int)

func gemmCheckpointWideAVX512(x, weights, dst []float32, m, k, n, lda, ldb int) {
	const columns = checkpointPanelColumns
	const width = 4 * columns
	parallelWork(n/width, m*k*width, func(lo, hi int) {
		scratch := getF32Raw(k * width)
		defer putF32(scratch)
		for p := lo; p < hi; p++ {
			col := p * width
			for part := range 4 {
				packed := (*scratch)[part*k*columns:][:k*columns]
				packCheckpointPanelF32(packed, weights[(col+part*columns)*ldb:], k, ldb)
			}
			i := 0
			for ; i+6 <= m; i += 6 {
				gemmCheckpointTile6x64AVX512(&x[i*lda], &(*scratch)[0], &dst[i*n+col], k, lda, n)
			}
			for ; i < m; i++ {
				row := x[i*lda:][:k]
				for part := range 4 {
					packed := (*scratch)[part*k*columns:][:k*columns]
					out := dst[i*n+col+part*columns:][:columns]
					gemmF32SmallM(row, packed, out, 0, columns, 1, k, columns)
				}
			}
		}
	})
}
