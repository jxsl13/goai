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
