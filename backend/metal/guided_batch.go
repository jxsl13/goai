//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// MaskedArgmaxRowsInto selects one allowed token per row on the device.
// Each row has ceil(width/32) mask words. A set bit permits that token.
// A row with no eligible logits produces -1.
func (b *DeviceBuffer) MaskedArgmaxRowsInto(width int, masks []uint32, indices []int32) error {
	rows := len(indices)
	if b.handle == nil || b.bytes != 4 || width <= 0 || width > math.MaxInt32 ||
		rows == 0 || rows > math.MaxInt32 || rows > b.n/width || rows > math.MaxUint32/width {
		return fmt.Errorf("metal: invalid shape %d×%d for masked argmax", rows, width)
	}
	stride := (width + 31) / 32
	if len(masks) != rows*stride {
		return fmt.Errorf("metal: mask length %d does not match %d rows of %d words", len(masks), rows, stride)
	}
	rc := C.mtl_devbuf_masked_greedy_rows(b.handle, (*C.uint32_t)(&masks[0]), C.int(width), C.int(rows), (*C.int)(unsafe.Pointer(&indices[0])))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: masked argmax failed (%d)", int(rc))
	}
	return nil
}

// MaskedLogprobsRowsInto returns the greedy token and its normalized log
// probability, followed by up to counts[row] top alternatives. Each output
// row has capacity+1 elements. A count of -1 requests the token only.
func (b *DeviceBuffer) MaskedLogprobsRowsInto(width int, masks []uint32, counts []int32, capacity int, ids []int32, scores []float32) error {
	rows := len(counts)
	if b.handle == nil || b.bytes != 4 || width <= 0 || width > math.MaxInt32 ||
		rows == 0 || rows > math.MaxInt32 || rows > b.n/width || rows > math.MaxUint32/width ||
		capacity < 0 || capacity > 20 {
		return fmt.Errorf("metal: invalid shape %d×%d for masked logprobs", rows, width)
	}
	size := rows * (capacity + 1)
	if len(masks) != rows*((width+31)/32) || len(ids) != size || len(scores) != size {
		return fmt.Errorf("metal: invalid masked logprobs buffer lengths")
	}
	for _, count := range counts {
		if count < -1 || int(count) > capacity {
			return fmt.Errorf("metal: invalid top-logprobs count %d", count)
		}
	}
	rc := C.mtl_devbuf_masked_logprobs(b.handle, (*C.uint32_t)(&masks[0]), (*C.int32_t)(&counts[0]),
		C.int(width), C.int(rows), C.int(capacity), (*C.int32_t)(&ids[0]), (*C.float)(&scores[0]))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: masked logprobs failed (%d)", int(rc))
	}
	return nil
}
