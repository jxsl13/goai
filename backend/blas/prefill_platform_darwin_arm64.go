//go:build blas && cgo && darwin && arm64 && goexperiment.simd

package blas

/*
int host_prefill_available(void);
*/
import "C"

func init() {
	if C.host_prefill_available() != 0 {
		attentionKernel = promptAttention
	}
}

func prefillWorkers(goLimit int) int { return min(goLimit, accelerateWorkerLimit) }
