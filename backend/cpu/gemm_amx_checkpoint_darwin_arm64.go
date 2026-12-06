//go:build goexperiment.simd

package cpu

import "github.com/jxsl13/goai/internal/bf16amx"

func matmulAMXCheckpoint(x, weights, dst []float32, m, k, n, lda, ldb int) {
	matmulAMXPackedWeights(x, dst, m, k, n, lda, func(panel []float32, col int) {
		bf16amx.PackF32Panel(panel, weights[col*ldb:], k, ldb, 32)
	})
}

func matmulAMXPackedWeights(x, dst []float32, m, k, n, lda int, packWeights func([]float32, int)) {
	const tile = 32
	fullRows := m &^ (tile - 1)
	remainder := m - fullRows
	paddedRows := (m + tile - 1) &^ (tile - 1)
	activations := getF32Raw(paddedRows*k + 64)
	defer putF32(activations)
	a := alignedF32(*activations, paddedRows*k)
	for row := 0; row < fullRows; row += tile {
		bf16amx.PackF32Panel(a[row*k:][:tile*k], x[row*lda:], k, lda, tile)
	}
	if remainder != 0 {
		last := a[fullRows*k:][:tile*k]
		clear(last)
		bf16amx.PackF32Panel(last, x[fullRows*lda:], k, lda, remainder)
	}
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		weightPage := getF32Raw(k*tile + 64)
		defer putF32(weightPage)
		b := alignedF32(*weightPage, k*tile)
		var tail []float32
		if remainder != 0 {
			tailPage := getF32Raw(tile*tile + 64)
			defer putF32(tailPage)
			tail = alignedF32(*tailPage, tile*tile)
		}
		for p := lo; p < hi; p++ {
			col := p * tile
			packWeights(b, col)
			for row := 0; row < fullRows; row += tile {
				bf16amx.TileF32(&a[row*k], &b[0], &dst[row*n+col], k, n)
			}
			if remainder != 0 {
				bf16amx.TileF32(&a[fullRows*k], &b[0], &tail[0], k, tile)
				for r := range remainder {
					copy(dst[(fullRows+r)*n+col:][:tile], tail[r*tile:][:tile])
				}
			}
		}
	})
}
