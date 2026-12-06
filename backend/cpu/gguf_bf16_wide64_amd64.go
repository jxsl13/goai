//go:build goexperiment.simd

package cpu

import "runtime"

//go:noescape
func gemmCheckpointTile6x64AVX512(a, panel, out *float32, k, ldc int)

func (w *residentBF16Weight) matmulWide64AVX512(input, dst []float32, m int) {
	const width, tileRows, panelColumns = 64, 6, checkpointBF16Columns
	k, n := w.k, w.n
	rowTiles := (m + tileRows - 1) / tileRows
	tiles := (n / width) * rowTiles
	workers := min(tiles, runtime.GOMAXPROCS(0))
	parallelWork(workers, m*k*n/workers, func(lo, hi int) {
		scratch := getF32Raw(k * width)
		defer putF32(scratch)
		packed := *scratch
		for tile, end := lo*tiles/workers, hi*tiles/workers; tile < end; {
			panel := tile / rowTiles
			next := min(end, (panel+1)*rowTiles)
			column := panel * width
			for c := 0; c < width; c += panelColumns {
				widenCheckpointBF16PanelAVX512(&packed[c*k], &w.packed[(column+c)*k], k)
			}
			row := (tile % rowTiles) * tileRows
			stop := min(m, (next-panel*rowTiles)*tileRows)
			for ; row+tileRows <= stop; row += tileRows {
				gemmCheckpointTile6x64AVX512(&input[row*k], &packed[0], &dst[row*n+column], k, n)
			}
			if row+4 <= stop {
				for c := 0; c < width; c += panelColumns {
					checkpointWidenedTile4x16AVX512(&input[row*k], &packed[c*k], &dst[row*n+column+c], k, k, n)
				}
				row += 4
			}
			for ; row < stop; row++ {
				a := input[row*k:][:k]
				for c := 0; c < width; c += panelColumns {
					gemmF32SmallM(a, packed[c*k:][:k*panelColumns], dst[row*n+column+c:][:panelColumns], 0, panelColumns, 1, k, panelColumns)
				}
			}
			tile = next
		}
	})
}
