//go:build goexperiment.simd

package gguf

//go:noescape
func packedQuantF32Tile16x16(input, weights, output *float32, k, ldc int)

var quantF32Tiler = newQuantTiler[float32]()

func quantDecodeAVX512F32(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	if !rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available {
		return false
	}
	return quantF32Tiler.decode(input, output, m, n, k, 16, 16, decode, packedQuantF32Tile16x16, true)
}
