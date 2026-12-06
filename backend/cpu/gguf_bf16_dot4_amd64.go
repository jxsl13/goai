//go:build goexperiment.simd && bf16dot4

package cpu

//go:noescape
func checkpointBF16FourAccumulators(x *float32, weights *uint16, dst *float32, features int)

func checkpointBF16AVX512Single(x *float32, weights *uint16, dst *float32, k, lda, ldc int) {
	if k < 128 || k%4 != 0 {
		checkpointBF16Tile1x16AVX512(x, weights, dst, k, lda, ldc)
		return
	}
	checkpointBF16FourAccumulators(x, weights, dst, k)
}
