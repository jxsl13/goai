//go:build goexperiment.simd

package cpu

import "simd/archsimd"

func matmulAMXCheckpoint(x, weights, dst []float32, m, k, n, lda, ldb int) {
	matmulAMXPackedWeights(x, dst, m, k, n, lda, func(panel []float32, col int) {
		packAMXCheckpointPanel(panel, weights[col*ldb:], k, ldb, 32)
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
		packAMXCheckpointPanel(a[row*k:][:tile*k], x[row*lda:], k, lda, tile)
	}
	if remainder != 0 {
		last := a[fullRows*k:][:tile*k]
		clear(last)
		packAMXCheckpointPanel(last, x[fullRows*lda:], k, lda, remainder)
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
				gemmF32TileAMX32x32(&a[row*k], &b[0], &dst[row*n+col], k, n)
			}
			if remainder != 0 {
				gemmF32TileAMX32x32(&a[fullRows*k], &b[0], &tail[0], k, tile)
				for r := range remainder {
					copy(dst[(fullRows+r)*n+col:][:tile], tail[r*tile:][:tile])
				}
			}
		}
	})
}

func packAMXCheckpointPanel(dst, weights []float32, k, stride, rows int) {
	const width = 32
	fullRows := rows &^ 3
	for col := 0; col < fullRows; col += 4 {
		w0, w1 := weights[col*stride:][:k], weights[(col+1)*stride:][:k]
		w2, w3 := weights[(col+2)*stride:][:k], weights[(col+3)*stride:][:k]
		for p := 0; p < k; p += 4 {
			a, b := checkpointBits(archsimd.LoadFloat32x4(w0[p:])), checkpointBits(archsimd.LoadFloat32x4(w1[p:]))
			c, d := checkpointBits(archsimd.LoadFloat32x4(w2[p:])), checkpointBits(archsimd.LoadFloat32x4(w3[p:]))
			lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
			hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
			tile := dst[p*width+col:]
			checkpointFloat(lo0.InterleaveLo(lo1)).Store(tile)
			checkpointFloat(lo0.InterleaveHi(lo1)).Store(tile[width:])
			checkpointFloat(hi0.InterleaveLo(hi1)).Store(tile[2*width:])
			checkpointFloat(hi0.InterleaveHi(hi1)).Store(tile[3*width:])
		}
	}
	for col := fullRows; col < rows; col++ {
		for feature, value := range weights[col*stride:][:k] {
			dst[feature*width+col] = value
		}
	}
}
