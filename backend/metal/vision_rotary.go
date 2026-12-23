//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/vision_rotary.metal
var visionRotarySource string

func init() {
	if Available() {
		C.mtl_set_vision_rotary_source((*C.char)(unsafe.Pointer(unsafe.StringData(visionRotarySource))), C.size_t(len(visionRotarySource)))
	}
}

func (m decodeRecorder) VisionRotary(queries, keys, angles gpudecode.Buffer, rows, heads, kvHeads, dim, half int) error {
	if m.r == nil || m.r.handle == nil || rows <= 0 || heads <= 0 || kvHeads <= 0 ||
		dim <= 0 || half <= 0 || half > dim/2 {
		return fmt.Errorf("metal: invalid vision rotary geometry")
	}
	q, k, a := decodeBuffer(queries), decodeBuffer(keys), decodeBuffer(angles)
	if q == nil || k == nil || a == nil || q.handle == nil || k.handle == nil || a.handle == nil ||
		q.bytes != 4 || k.bytes != 4 || a.bytes != 4 || rows > q.n/dim/heads ||
		rows > k.n/dim/kvHeads || rows > a.n/half/2 {
		return fmt.Errorf("metal: invalid vision rotary buffers")
	}
	m.r.takeBarrier()
	rc := C.mtl_record_vision_rotary(m.r.handle, q.handle, k.handle, a.handle,
		C.int(rows), C.int(heads), C.int(kvHeads), C.int(dim), C.int(half))
	runtime.KeepAlive(q)
	runtime.KeepAlive(k)
	runtime.KeepAlive(a)
	if rc != 0 {
		return fmt.Errorf("metal: vision rotary recording failed (%d)", int(rc))
	}
	return nil
}

// VisionAttention records non-causal attention over the entire image.
func (m decodeRecorder) VisionAttention(q, k, v, out gpudecode.Buffer, rows, heads, dim int, scale float32) error {
	if dim == 64 {
		return m.MHA(q, k, v, out, rows, rows, heads*dim, heads, heads, dim, 0, 0, scale)
	}
	if dim != 72 || rows < 32 {
		return backend.ErrQuantUnsupported
	}
	if m.r == nil || m.r.handle == nil || heads <= 0 {
		return fmt.Errorf("metal: invalid vision attention geometry")
	}
	buffers := [...]*DeviceBuffer{decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(out)}
	for _, b := range buffers {
		if b == nil || b.handle == nil || b.bytes != 4 || rows > b.n/dim/heads {
			return fmt.Errorf("metal: invalid vision attention buffers")
		}
	}
	rc := C.mtl_record_vision_attention(m.r.handle, buffers[0].handle, buffers[1].handle, buffers[2].handle, buffers[3].handle, C.int(rows), C.int(heads), C.float(scale), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return backend.ErrQuantUnsupported
	}
	return nil
}
