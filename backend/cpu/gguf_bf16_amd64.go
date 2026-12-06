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
func checkpointBF16Tile8x16AVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile16x16BroadcastAVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16Tile24x16BroadcastAVX512(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

func checkpointBF16WideRowKernel(rows int, input []float32) func(*float32, *uint16, *float32, int, int, int) {
	if !gemmHasAVX512 || rows != 16 && rows != 24 {
		return nil
	}
	// The scalar memory operand exchanges the two multiplicands. Use the
	// ordinary kernel for NaN inputs to preserve payload selection.
	for _, value := range input {
		if value != value {
			return nil
		}
	}
	if rows == 16 {
		return checkpointBF16Tile16x16BroadcastAVX512
	}
	return checkpointBF16Tile24x16BroadcastAVX512
}

func checkpointBF16EightRows(x *float32, weights *uint16, dst *float32, k, lda, ldc int) bool {
	if !gemmHasAVX512 {
		return false
	}
	checkpointBF16Tile8x16AVX512(x, weights, dst, k, lda, ldc)
	return true
}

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
	if !gemmHasAVX512 {
		if m < 128 || m > 512 || k < 512 || k > 8192 || k%4 != 0 || n < 192 {
			return false
		}
		w.matmulWideAVX2(input, dst, m)
		return true
	}

	minColumns := 512
	if m >= 128 {
		minColumns = 192
	}
	if m < 32 || m > 512 || k < 512 || k > 8192 || k%4 != 0 ||
		n < minColumns || n%(2*checkpointBF16Columns) != 0 {
		return false
	}
	gemmCheckpointPanelsAVX512WithPack(input, dst, m, k, n, k, func(first, second []float32, col int) {
		widenCheckpointBF16Panel(&first[0], &w.packed[col*k], k)
		widenCheckpointBF16Panel(&second[0], &w.packed[(col+checkpointBF16Columns)*k], k)
	})
	return true
}

func (w *residentBF16Weight) matmulWideAVX2(input, dst []float32, m int) {
	k, n := w.k, w.n
	const columns = checkpointBF16Columns
	const rows = 6
	parallelWork(n/columns, m*k*columns, func(lo, hi int) {
		scratch := getF32Raw(k * columns)
		defer putF32(scratch)
		panel := *scratch
		for tile := lo; tile < hi; tile++ {
			col := tile * columns
			widenCheckpointBF16PanelAVX2(&panel[0], &w.packed[col*k], k)
			row := 0
			for ; row+rows <= m; row += rows {
				gemmF32Tile6x16AVX2(&input[row*k], &panel[0], &dst[row*n+col], k, k, columns, n)
			}
			for ; row < m; row++ {
				gemmF32SmallM(input[row*k:][:k], panel, dst[row*n+col:][:columns], 0, columns, 1, k, columns)
			}
		}
	})
}

func checkpointBF16GroupProjection(input []float32) (func(*uint16, *float32, int, int), *[]float64) {
	return func(weights *uint16, output *float32, k, n int) {
		checkpointBF16Tile2x16(&input[0], weights, output, k, k, n, 1)
	}, nil
}
