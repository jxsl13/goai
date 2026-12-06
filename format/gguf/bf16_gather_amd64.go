package gguf

var rawBF16GatherAvailable = haveRawBF16Gather()

func haveRawBF16Gather() bool

//go:noescape
func rawBF16GatherTile(input *float64, weights *byte, output *float32, k int)

//go:noescape
func rawBF16GatherTile2x8(input *float64, weights *byte, output *float32, k, ldc int)

//go:noescape
func rawBF16GatherTile4x8(input *float64, weights *byte, output *float32, k, ldc int)

func bf16DecodeGather(input []float32, weights []byte, output []float32) bool {
	return bf16DecodeGatherBatch(input, weights, output, 1, len(output), len(input))
}

func bf16DecodeGatherBatch(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const columns = 8
	if !rawBF16GatherAvailable || m <= 0 || m > 8 || k < 2 || k > 1<<20 || n < columns {
		return false
	}
	x := make([]float64, m*k)
	for i := range x {
		x[i] = float64(input[i])
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			w := &weights[j*rowBytes]
			row := 0
			for ; row+4 <= m; row += 4 {
				rawBF16GatherTile4x8(&x[row*k], w, &output[row*n+j], k, n)
			}
			for ; row+2 <= m; row += 2 {
				rawBF16GatherTile2x8(&x[row*k], w, &output[row*n+j], k, n)
			}
			if row < m {
				rawBF16GatherTile(&x[row*k], w, &output[row*n+j], k)
			}
			for r := range m {
				for col := j; col < j+columns; col++ {
					if value := output[r*n+col]; value != value {
						output[r*n+col] = float32(dotBF16Row(input[r*k:(r+1)*k], weights[col*rowBytes:][:rowBytes]))
					}
				}
			}
		}
		for col := j; col < hi; col++ {
			weightRow := weights[col*rowBytes:][:rowBytes]
			for r := range m {
				output[r*n+col] = float32(dotBF16Row(input[r*k:(r+1)*k], weightRow))
			}
		}
	})
	return true
}
