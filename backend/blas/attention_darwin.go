//go:build blas && cgo

package blas

// The M2 Pro shares the thread budget used for short matrix products.
var attentionWorkerLimit = 1

func nativeAttentionWorkers(goLimit int) int { return min(goLimit, attentionWorkerLimit) }
