package gguf

//go:noescape
func packedQuantF64Tile16x8(input *float64, weights *float64, output *float32, k, ldc int)

//go:noescape
func packedQuantF64Tile8x4(input *float64, weights *float64, output *float32, k, ldc int)

func quantDecodeExactNative(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	if rawBF16GatherAvailable || rawBF16ContiguousAVX512Available {
		return quantDecodeExactTiled(input, output, m, n, k, 16, 8, decode, packedQuantF64Tile16x8)
	}
	if rawBF16AVX2Available {
		return quantDecodeExactTiled(input, output, m, n, k, 8, 4, decode, packedQuantF64Tile8x4)
	}
	return false
}
