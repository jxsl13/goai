//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/relative_attention.metal
var relativeAttentionSource string

func init() {
	C.mtl_set_relative_attention_source((*C.char)(unsafe.Pointer(unsafe.StringData(relativeAttentionSource))), C.size_t(len(relativeAttentionSource)))
}

// MHARelative128 records causal attention for 128-wide heads with query-specific
// relative-position terms and learned sink logits. KV stores half-precision rows
// in time order, wrapping when a sliding window is requested.
func (m decodeRecorder) MHARelative128(q, r, k, v, bias, sink, out gpudecode.Buffer,
	heads, kvHeads, relativeDim, relativeRows, firstPos, rows, capacity, window int, scale float32) error {
	if m.r == nil || m.r.handle == nil || heads < 1 || heads > math.MaxInt32/128 || kvHeads < 1 || heads%kvHeads != 0 ||
		relativeDim < 1 || relativeDim > 32 || relativeRows < 1 || relativeRows > math.MaxInt32 ||
		rows < 1 || rows > math.MaxInt32 || firstPos < 0 || firstPos > math.MaxInt32-rows ||
		capacity < 1 || capacity > math.MaxInt32 || window < 0 || window > capacity || !(scale > 0) || scale > math.MaxFloat32 {
		return fmt.Errorf("metal: invalid relative attention geometry")
	}
	occupied := firstPos + rows
	if window > 0 {
		occupied = min(occupied, window+rows-1)
	}
	if occupied > capacity {
		return fmt.Errorf("metal: relative attention cache does not contain every query's visible rows")
	}
	inputs := [...]gpudecode.Buffer{q, r, k, v, bias, sink, out}
	widths := [...]int{heads * 128, heads * relativeDim, kvHeads * 128, kvHeads * 128, relativeDim, heads, heads * 128}
	heights := [...]int{rows, rows, capacity, capacity, relativeRows, rows, rows}
	var handles [len(inputs)]unsafe.Pointer
	for i, input := range inputs {
		b, ok := input.(*DeviceBuffer)
		bytes := 4
		if i == 2 || i == 3 {
			bytes = 2
		}
		if !ok || b == nil || b.handle == nil || b.bytes != bytes || b.n/heights[i] < widths[i] {
			return fmt.Errorf("metal: invalid relative attention buffer %d", i)
		}
		handles[i] = b.handle
	}
	rc := C.mtl_recorder_mha_relative128(m.r.handle, handles[0], handles[1], handles[2], handles[3], handles[4], handles[5], handles[6],
		C.int(heads), C.int(kvHeads), C.int(relativeDim), C.int(relativeRows), C.int(firstPos), C.int(rows),
		C.int(capacity), C.int(window), C.float(scale), m.r.takeBarrier())
	runtime.KeepAlive(inputs)
	if rc != 0 {
		return fmt.Errorf("metal: relative attention failed (%d)", int(rc))
	}
	return nil
}
