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
