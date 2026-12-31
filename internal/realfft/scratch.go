package realfft

import (
	"math/bits"
	"sync/atomic"
)

// The first axis overwrites every frequency read by the second. Keep
// at most one idle plane buffer per size class, less than 16 MiB total.
// A concurrent transform never waits for a buffer or sees a live one.
var planeBuffers [20]atomic.Pointer[[]complex128]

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
