package cpu

import (
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
)

func init() {
	if bf16amx.Available() {
		prepareConvF32AMX = newConvF32AMX
	}
}

func newConvF32AMX(wt []float64, k, n int) (func(a, c []float64, rows int), func()) {
	const rowTile, columnTile = 16, 32
	packed := getF64GemmPack(n*k + 32)
	weights := alignF64GemmPanel(*packed, n*k)
	parallelWork(n/columnTile, columnTile*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			j := tile * columnTile
			packF64AMXPanel(weights[j*k:][:columnTile*k], wt, j, columnTile, k, n, true)
		}
	})
	return func(a, c []float64, rows int) {
		if rows < rowTile {
			gemmConvF32Band(a, wt, c, 0, rows, k, n)
			return
		}
		tile := getF64GemmPack(rowTile*k + 32)
		defer putF64GemmPack(tile)
		left := alignF64GemmPanel(*tile, rowTile*k)
		end := rows - rows%rowTile
		for i := 0; i < end; i += rowTile {
			packF64AMXPanel(left, a, i, rowTile, k, k, false)
			for j := 0; j < n; j += columnTile {
				bf16amx.TileF64(&left[0], &weights[j*k], &c[i*n+j], k, n)
			}
		}
		// Use the same scalar arithmetic as the ordinary path for exceptional
		// products, including NaN payloads.
		for _, v := range c[:end*n] {
			if math.Float64bits(v)&0x7ff0000000000000 == 0x7ff0000000000000 {
				clear(c[:end*n])
				gemmF64BandPortable(a, wt, c, 0, rows, k, n)
				return
			}
		}
		if end < rows {
			gemmConvF32Band(a, wt, c, end, rows, k, n)
		}
	}, func() { putF64GemmPack(packed) }
}
