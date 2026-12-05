//go:build goexperiment.simd

package cpu

var bf16CheckpointSupported = gemmHasAVX512

//go:noescape
func checkpointBF16Tile1x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile2x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile4x16(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointWidenedTile4x16(x, weights, dst *float32, k, lda, ldc int)

//go:noescape
func widenCheckpointBF16Panel(dst *float32, weights *uint16, features int)

func checkpointBF16Tile2x16(x *float32, weights *uint16, dst *float32, k, lda, ldc, rows int) {
	if rows == 1 {
		checkpointBF16Tile1x16AVX512(x, weights, dst, k, lda, ldc)
		return
	}
	checkpointBF16Tile2x16AVX512(x, weights, dst, k, lda, ldc)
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
