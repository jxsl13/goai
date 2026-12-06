//go:build goexperiment.simd && (amd64 || (arm64 && !bf16resident))

package cpu

import "math"

const checkpointBF16Columns = 16

func (w *residentBF16Weight) matmul(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	if m == 32 {
		if kernel := checkpointBF16WideRowKernel(16, input[:m*k]); kernel != nil {
			const tile = checkpointBF16Columns
			parallelWork(n/tile, m*k*tile, func(lo, hi int) {
				for t := lo; t < hi; t++ {
					weights := &w.packed[t*k*tile]
					kernel(&input[0], weights, &dst[t*tile], k, k, n)
					kernel(&input[16*k], weights, &dst[16*n+t*tile], k, k, n)
				}
			})
			return true
		}
	}
	if m == 64 {
		if kernel24 := checkpointBF16WideRowKernel(24, input[:m*k]); kernel24 != nil {
			kernel16 := checkpointBF16WideRowKernel(16, nil)
			const tile = checkpointBF16Columns
			parallelWork(n/tile, m*k*tile, func(lo, hi int) {
				for t := lo; t < hi; t++ {
					weights := &w.packed[t*k*tile]
					kernel24(&input[0], weights, &dst[t*tile], k, k, n)
					kernel24(&input[24*k], weights, &dst[24*n+t*tile], k, k, n)
					kernel16(&input[48*k], weights, &dst[48*n+t*tile], k, k, n)
				}
			})
			return true
		}
	}
	if w.matmulWide(input, dst, m) {
		return true
	}
	if m >= 128 {
		w.denseMatMul(input, dst, m)
		return true
	}
	const tile = checkpointBF16Columns
	if m == 16 || m == 24 {
		if kernel := checkpointBF16WideRowKernel(m, input[:m*k]); kernel != nil {
			parallelWork(n/tile, m*k*tile, func(lo, hi int) {
				for t := lo; t < hi; t++ {
					kernel(&input[0], &w.packed[t*k*tile], &dst[t*tile], k, k, n)
				}
			})
			return true
		}
	}
	parallelBF16PromptWork(n/tile, m*k*tile, m, func(lo, hi int) {
		var panel []float32
		if m > 8 {
			scratch := getF32Raw(k * tile)
			defer putF32(scratch)
			panel = *scratch
		}
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			if m == 8 && checkpointBF16EightRows(&input[0], weights, &dst[col], k, k, n) {
				continue
			}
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
