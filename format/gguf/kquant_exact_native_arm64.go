package gguf

//go:noescape
func packedQuantF64Tile8x4(input *float64, weights *float64, output *float32, k, ldc int)

func quantDecodeExactNative(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	if quantDecodeExactAMX(input, output, m, n, k, decode) {
		return true
	}
	return quantDecodeExactNEON(input, output, m, n, k, decode)
}

func quantDecodeExactNEON(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	return quantF64Tiler.decode(input, output, m, n, k, 8, 4, decode, packedQuantF64Tile8x4, false)
}
