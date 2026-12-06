//go:build goexperiment.simd && !bf16resident

package cpu

const bf16CheckpointSupported = true

//go:noescape
func checkpointBF16Tile2x16(x *float32, weights *uint16, dst *float32, k, lda, ldc, rows int)

//go:noescape
func checkpointBF16Tile4x16(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func widenCheckpointBF16Panel(dst *float32, weights *uint16, features int)

func checkpointWidenedTile4x16(x, weights, dst *float32, k, lda, ldc int) {
	gemmF32Tile4x16Neon(x, weights, dst, k, lda, checkpointBF16Columns, ldc)
}

func (*residentBF16Weight) matmulWide(_, _ []float32, _ int) bool { return false }

func checkpointBF16EightRows(*float32, *uint16, *float32, int, int, int) bool {
	return false
}

func checkpointBF16BroadcastRows(int, []float32) func(*float32, *uint16, *float32, int, int, int) {
	return nil
}
