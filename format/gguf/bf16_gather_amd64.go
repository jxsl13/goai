package gguf

import "runtime"

var rawBF16GatherAvailable = runtime.GOOS == "linux" && haveRawBF16Gather()

func haveRawBF16Gather() bool

//go:noescape
func rawBF16GatherTile(input *float64, weights *byte, output *float32, k int)

func bf16DecodeGather(input []float32, weights []byte, output []float32) bool {
	const columns = 8
	k, n := len(input), len(output)
	if !rawBF16GatherAvailable || k < 2 || k > 1<<20 || n < columns {
		return false
	}
	x := make([]float64, k)
	for i, value := range input {
		x[i] = float64(value)
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			rawBF16GatherTile(&x[0], &weights[j*rowBytes], &output[j], k)
			for col := j; col < j+columns; col++ {
				if output[col] != output[col] {
					output[col] = float32(dotBF16Row(input, weights[col*rowBytes:][:rowBytes]))
				}
			}
		}
		for ; j < hi; j++ {
			output[j] = float32(dotBF16Row(input, weights[j*rowBytes:][:rowBytes]))
		}
	})
	return true
}

//go:noescape
func rawBF16GatherTile2x8(input *float64, weights *byte, output *float32, k, ldc int)

//go:noescape
func rawBF16GatherTile4x8(input *float64, weights *byte, output *float32, k, ldc int)

//go:noescape
func rawBF16GatherTile8x8(input *float64, weights *byte, output *float32, k, ldc int)

//go:noescape
func rawBF16GatherTile16x8(input *float64, weights *byte, output *float32, k, ldc int)

func bf16DecodeGatherBatch(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const columns = 8
	if !rawBF16GatherAvailable || n < columns || k < 2 || k > 1<<20 {
		return false
	}
	if m < 2 || m > 64 {
		return false
	}
	tileRows := 8
	kernel := rawBF16GatherTile8x8
	if m == 32 {
		tileRows = 16
		kernel = rawBF16GatherTile16x8
	}
	x := make([]float64, m*k)
	for i := range x {
		x[i] = float64(input[i])
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		col := lo
		for ; col+columns <= hi; col += columns {
			w := &weights[col*rowBytes]
			row := 0
			for ; row+tileRows <= m; row += tileRows {
				kernel(&x[row*k], w, &output[row*n+col], k, n)
			}
			if row+4 <= m {
				rawBF16GatherTile4x8(&x[row*k], w, &output[row*n+col], k, n)
				row += 4
			}
			if row+2 <= m {
				rawBF16GatherTile2x8(&x[row*k], w, &output[row*n+col], k, n)
				row += 2
			}
			if row < m {
				rawBF16GatherTile(&x[row*k], w, &output[row*n+col], k)
			}
		}
		for ; col < hi; col++ {
			weightRow := weights[col*rowBytes:][:rowBytes]
			for row := range m {
				output[row*n+col] = float32(dotBF16Row(input[row*k:(row+1)*k], weightRow))
			}
		}
	})
	// Preserve the existing batch fallback and its NaN payload selection.
	for _, value := range output {
		if value != value {
			return false
		}
	}
	return true
}
