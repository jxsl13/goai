package gguf

import "runtime"

var rawBF16GatherAvailable = runtime.GOOS == "linux" && haveRawBF16Gather()

func haveRawBF16Gather() bool

//go:noescape
func rawBF16GatherTile(input *float64, weights *byte, output *float32, k int)

//go:noescape
func rawBF16GatherTile1x16(input *float64, weights *byte, output *float32, k int)

func bf16DecodeGather(input []float32, weights []byte, output []float32) bool {
	const columns = 16
	k, n := len(input), len(output)
	if !rawBF16GatherAvailable || k < 2 || k > 1<<20 || n < 8 {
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
			rawBF16GatherTile1x16(&x[0], &weights[j*rowBytes], &output[j], k)
		}
		if j+8 <= hi {
			rawBF16GatherTile(&x[0], &weights[j*rowBytes], &output[j], k)
			j += 8
		}
		for col := lo; col < j; col++ {
			if output[col] != output[col] {
				output[col] = float32(dotBF16Row(input, weights[col*rowBytes:][:rowBytes]))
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

func bf16DecodeGatherBatch(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const columns = 8
	if !rawBF16GatherAvailable || n < columns || k < 2 || k > 1<<20 {
		return false
	}
	tileRows := 4
	kernel := rawBF16GatherTile4x8
	switch m {
	case 2:
		tileRows = 2
		kernel = rawBF16GatherTile2x8
	case 4:
	case 8:
		tileRows = 8
		kernel = rawBF16GatherTile8x8
	default:
		return false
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
			for row := 0; row < m; row += tileRows {
				kernel(&x[row*k], w, &output[row*n+col], k, n)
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
