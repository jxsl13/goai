package gguf

import "sync"

//go:noescape
func packRawBF16Panel8(dst *uint16, weights *byte, k int)

//go:noescape
func packedBF16Tile16x8(input *float64, weights *uint16, output *float32, k, ldc int)

var transientBF16WeightPool = sync.Pool{
	New: func() any { return new([]uint16) },
}

// bf16DecodePackedAVX512 transposes each compact weight panel once for
// all input row tiles and retains the scalar F64 accumulation order.
func bf16DecodePackedAVX512(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const columns, rows = 8, 16
	if (!rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available) ||
		m < 64 || m > 256 || m%rows != 0 || n < 128 || k < 128 || k > 8192 || k%8 != 0 {
		return false
	}
	x, scratch := packNativeF64Input(input, m, k, rows)
	defer scratch.release()
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		holder := transientBF16WeightPool.Get().(*[]uint16)
		defer transientBF16WeightPool.Put(holder)
		if cap(*holder) < k*columns {
			*holder = make([]uint16, k*columns)
		}
		panel := (*holder)[:k*columns]
		column := lo
		for ; column+columns <= hi; column += columns {
			packRawBF16Panel8(&panel[0], &weights[column*rowBytes], k)
			for row := 0; row < m; row += rows {
				packedBF16Tile16x8(&x[row*k], &panel[0], &output[row*n+column], k, n)
			}
		}
		for ; column < hi; column++ {
			weightRow := weights[column*rowBytes:][:rowBytes]
			for r := range m {
				output[r*n+column] = float32(dotBF16Row(input[r*k:][:k], weightRow))
			}
		}
	})
	// Let the existing fallbacks preserve NaN payload selection.
	for _, value := range output {
		if value != value {
			return false
		}
	}
	return true
}

func packNativeF64Input(input []float32, m, k, rows int) ([]float64, *rawBF16Scratch) {
	x, scratch := borrowRawBF16Input(m * k)
	// Pack each tile by feature so the kernel reads adjacent activations.
	qmatmulParallelChunks(m/rows, rows*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			from := tile * rows * k
			src, dst := input[from:][:rows*k], x[from:][:rows*k]
			for feature := range k {
				values := dst[feature*rows:][:rows]
				for row := range rows {
					values[row] = float64(src[row*k+feature])
				}
			}
		}
	})
	return x, scratch
}
