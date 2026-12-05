//go:build blas && cgo && goexperiment.simd

package blas

func init() { attentionKernel = promptAttention }

func prefillWorkers(goLimit int) int {
	return max(1, nativeAttentionWorkers(goLimit))
}
