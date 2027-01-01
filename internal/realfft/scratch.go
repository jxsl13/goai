package realfft

import (
	"math/bits"
	"sync/atomic"
)

// The first axis overwrites every frequency read by the second. Keep
// at most one idle plane buffer per size class, less than 32 MiB total.
// A concurrent transform never waits for a buffer or sees a live one.
var planeBuffers [21]atomic.Pointer[[]complex128]

func acquirePlane(n int) (*[]complex128, int) {
	class := bits.Len(uint(n - 1))
	if class < len(planeBuffers) {
		if buf := planeBuffers[class].Swap(nil); buf != nil {
			return buf, class
		}
		n = 1 << class
	}
	v := make([]complex128, n)
	return &v, class
}

func releasePlane(buf *[]complex128, class int) {
	if class < len(planeBuffers) {
		planeBuffers[class].CompareAndSwap(nil, buf)
	}
}

// Keep up to 16 idle buffers per size across collections, under
// 4 MiB total. Contended transforms can allocate without waiting.
// Each axis pass overwrites the scratch before reading it.
var workerBuffers [14][16]atomic.Pointer[[]complex128]

const maxCachedWorker = 1 << (len(workerBuffers) - 1)

func acquireWorker(n int) (*[]complex128, int) {
	class := bits.Len(uint(n - 1))
	if class < len(workerBuffers) {
		slots := &workerBuffers[class]
		for i := range slots {
			if buf := slots[i].Load(); buf != nil && slots[i].CompareAndSwap(buf, nil) {
				return buf, class
			}
		}
		n = 1 << class
	}
	v := make([]complex128, n)
	return &v, class
}

func releaseWorker(buf *[]complex128, class int) {
	if class < len(workerBuffers) {
		slots := &workerBuffers[class]
		for i := range slots {
			if slots[i].Load() == nil && slots[i].CompareAndSwap(nil, buf) {
				return
			}
		}
	}
}
