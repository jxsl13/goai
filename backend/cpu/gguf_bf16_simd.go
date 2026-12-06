//go:build goexperiment.simd && (amd64 || (arm64 && !bf16resident))

package cpu

import "math"

const checkpointBF16Columns = 16

var (
	checkpointBF16DecodeColumns = checkpointBF16Columns
	checkpointBF16Decode64      func(*float32, *uint16, *float32, int)
)

func (w *residentBF16Weight) decodeTileCount() int {
	return (w.n + checkpointBF16DecodeColumns - 1) / checkpointBF16DecodeColumns
}

func (w *residentBF16Weight) decodeTiles(input, dst []float32, lo, hi int) {
	columns := checkpointBF16DecodeColumns
	col, end := lo*columns, min(hi*columns, w.n)
	if checkpointBF16Decode64 != nil {
		for ; col+columns <= end; col += columns {
			checkpointBF16Decode64(&input[0], &w.packed[col*w.k], &dst[col], w.k)
		}
	}
	for ; col < end; col += checkpointBF16Columns {
		checkpointBF16Tile2x16(&input[0], &w.packed[col*w.k], &dst[col], w.k, w.k, w.n, 1)
	}
}

func (w *residentBF16Weight) matmul(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	if m == 1 {
		parallelWork(w.decodeTileCount(), k*checkpointBF16DecodeColumns, func(lo, hi int) {
			w.decodeTiles(input, dst, lo, hi)
		})
		return true
	}
	if w.matmulWide(input, dst, m) {
		return true
	}
	if m >= 128 {
		w.denseMatMul(input, dst, m)
		return true
	}
	const tile = checkpointBF16Columns
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		var panel []float32
		if m > 8 {
			scratch := getF32Raw(k * tile)
			defer putF32(scratch)
			panel = *scratch
		}
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			if panel != nil {
				widenCheckpointBF16Panel(&panel[0], weights, k)
			}
			row := 0
			for ; row+4 <= m; row += 4 {
				if panel != nil {
					checkpointWidenedTile4x16(&input[row*k], &panel[0], &dst[row*n+col], k, k, n)
				} else {
					checkpointBF16Tile4x16(&input[row*k], weights, &dst[row*n+col], k, k, n)
				}
			}
			for ; row+2 <= m; row += 2 {
				checkpointBF16Tile2x16(&input[row*k], weights, &dst[row*n+col], k, k, n, 2)
			}
			if row < m {
				checkpointBF16Tile2x16(&input[row*k], weights, &dst[row*n+col], k, k, n, 1)
			}
		}
	})
	return true
}

// denseMatMul widens the packed weights in temporary storage for larger batches.
func (w *residentBF16Weight) denseMatMul(input, dst []float32, m int) {
	k, n := w.k, w.n
	scratch := getF32Raw(k * n)
	defer putF32(scratch)
	dense := *scratch
	const tile = checkpointBF16Columns
	parallelWork(k, n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := dense[i*n:][:n]
			for t := range n / tile {
				block := w.packed[(t*k+i)*tile:][:tile]
				for j, bits := range block {
					row[t*tile+j] = math.Float32frombits(uint32(bits) << 16)
				}
			}
		}
	})
	gemmF32(input, dense, dst, m, k, n)
}
