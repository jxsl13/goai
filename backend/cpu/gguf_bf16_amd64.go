//go:build goexperiment.simd

package cpu

import "simd/archsimd"

var bf16CheckpointSupported = gemmHasAVX512 || gemmHasFMA && archsimd.X86.AVX2()

//go:noescape
func checkpointBF16Tile1x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile1x16AVX2(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile2x16AVX2(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile4x16AVX2(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointWidenedTile4x16AVX2(x, weights, dst *float32, k, lda, ldc int)

//go:noescape
func widenCheckpointBF16PanelAVX2(dst *float32, weights *uint16, features int)

//go:noescape
func checkpointBF16Tile2x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile4x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointWidenedTile4x16AVX512(x, weights, dst *float32, k, lda, ldc int)

//go:noescape
func widenCheckpointBF16PanelAVX512(dst *float32, weights *uint16, features int)

var (
	checkpointBF16Tile1       = checkpointBF16Tile1x16AVX2
	checkpointBF16Tile2       = checkpointBF16Tile2x16AVX2
	checkpointBF16Tile4x16    = checkpointBF16Tile4x16AVX2
	checkpointWidenedTile4x16 = checkpointWidenedTile4x16AVX2
	widenCheckpointBF16Panel  = widenCheckpointBF16PanelAVX2
)

func init() {
	if gemmHasAVX512 {
		checkpointBF16Tile1 = checkpointBF16Tile1x16AVX512
		checkpointBF16Tile2 = checkpointBF16Tile2x16AVX512
		checkpointBF16Tile4x16 = checkpointBF16Tile4x16AVX512
		checkpointWidenedTile4x16 = checkpointWidenedTile4x16AVX512
		widenCheckpointBF16Panel = widenCheckpointBF16PanelAVX512
	}
}

func checkpointBF16Tile2x16(x *float32, weights *uint16, dst *float32, k, lda, ldc, rows int) {
	if rows == 1 {
		checkpointBF16Tile1(x, weights, dst, k, lda, ldc)
		return
	}
	checkpointBF16Tile2(x, weights, dst, k, lda, ldc)
}

func (w *residentBF16Weight) matmulWide(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	minColumns := 512
	if m >= 128 {
		minColumns = 192
	}
	if !gemmHasAVX512 || m < 32 || m > 512 || k < 512 || k > 8192 || k%4 != 0 ||
		n < minColumns || n%(2*checkpointBF16Columns) != 0 {
		return false
	}
	gemmCheckpointPanelsAVX512WithPack(input, dst, m, k, n, k, func(first, second []float32, col int) {
		widenCheckpointBF16Panel(&first[0], &w.packed[col*k], k)
		widenCheckpointBF16Panel(&second[0], &w.packed[(col+checkpointBF16Columns)*k], k)
	})
	return true
}
