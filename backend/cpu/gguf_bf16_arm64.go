//go:build goexperiment.simd && !bf16resident

package cpu

import (
	"unsafe"

	"github.com/jxsl13/goai/internal/simd"
)

const bf16CheckpointSupported = true

//go:noescape
func checkpointBF16Tile2x16(x *float32, weights *uint16, dst *float32, k, lda, ldc, rows int)

//go:noescape
func checkpointBF16Tile4x16(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

func widenCheckpointBF16Panel(dst *float32, weights *uint16, features int) {
	simd.WidenBF16LE(unsafe.Slice(dst, features*16), unsafe.Slice((*byte)(unsafe.Pointer(weights)), features*32))
}

func checkpointWidenedTile4x16(x, weights, dst *float32, k, lda, ldc int) {
	gemmF32Tile4x16Neon(x, weights, dst, k, lda, checkpointBF16Columns, ldc)
}

func checkpointBF16EightRows(*float32, *uint16, *float32, int, int, int) bool {
	return false
}

func checkpointBF16WideRowKernel(int, []float32) func(*float32, *uint16, *float32, int, int, int) {
	return nil
}
