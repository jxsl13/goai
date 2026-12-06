//go:build amd64 && bf16resident && !goexperiment.simd

package cpu

const checkpointBF16Columns = 8

var bf16CheckpointSupported = exactBF16AVX512Available()

func exactBF16AVX512Available() bool

//go:noescape
func exactBF16Tile1x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func exactBF16Tile2x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func exactBF16Tile4x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func exactBF16Tile8x8(x *float64, weights *uint16, dst *float32, k, lda, ldc int)

func (w *residentBF16Weight) matmul(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	buffer := getF64(m * k)
	defer putF64(buffer)
	x := *buffer
	for i := range x {
		x[i] = float64(input[i])
	}
	const tile = checkpointBF16Columns
	parallelBF16PromptWork(n/tile, m*k*tile, m, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			row := 0
			for ; row+8 <= m; row += 8 {
				exactBF16Tile8x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
			}
			for ; row+4 <= m; row += 4 {
				exactBF16Tile4x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
			}
			for ; row+2 <= m; row += 2 {
				exactBF16Tile2x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
			}
			if row < m {
				exactBF16Tile1x8(&x[row*k], weights, &dst[row*n+col], k, k, n)
			}
		}
	})
	for _, value := range dst {
		if value != value {
			return false
		}
	}
	return true
}

func checkpointBF16GroupProjection(input []float32) (func(*uint16, *float32, int, int), *[]float64) {
	buffer := getF64(len(input))
	values := *buffer
	for i, v := range input {
		values[i] = float64(v)
	}
	return func(weights *uint16, output *float32, k, n int) {
		exactBF16Tile1x8(&values[0], weights, output, k, k, n)
	}, buffer
}
