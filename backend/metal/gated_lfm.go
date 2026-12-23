//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/gated_lfm.metal
var gatedLFMSource string

var initGatedLFM = sync.OnceValue(func() error {
	rc := C.mtl_init_gated_lfm((*C.char)(unsafe.Pointer(unsafe.StringData(gatedLFMSource))), C.size_t(len(gatedLFMSource)))
	if rc != 0 {
		return fmt.Errorf("metal: initialize Liquid gated kernels (%d)", int(rc))
	}
	return nil
})

// GatedShortConvolution filters B×X from packed [B,C,X] rows, applies C,
// and writes the new history without overwriting the old one.
func (m decodeRecorder) GatedShortConvolution(projected, filter, history, next, out gpudecode.Buffer, width, rows, taps int, reset bool) error {
	if m.r == nil || m.r.handle == nil || width < 1 || width > math.MaxInt32/3 || rows < 1 ||
		rows > math.MaxInt32/(3*width) || taps < 2 || taps > math.MaxInt32/width ||
		rows > math.MaxInt32/width-taps+1 {
		return fmt.Errorf("metal: invalid gated short convolution geometry")
	}
	buffers := [...]gpudecode.Buffer{projected, filter, history, next, out}
	lengths := [...]int{3 * width * rows, width * taps, width * (taps - 1), width * (taps - 1), width * rows}
	var handles [len(buffers)]unsafe.Pointer
	for i, buffer := range buffers {
		b, ok := buffer.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < lengths[i] {
			return fmt.Errorf("metal: invalid gated short convolution buffer %d", i)
		}
		handles[i] = b.handle
	}
	if handles[2] == handles[3] {
		return fmt.Errorf("metal: gated short convolution requires disjoint history buffers")
	}
	if err := initGatedLFM(); err != nil {
		return err
	}
	var resetFlag C.int
	if reset {
		resetFlag = 1
	}
	rc := C.mtl_record_gated_short_convolution(m.r.handle, handles[0], handles[1], handles[2], handles[3], handles[4],
		C.int(width), C.int(rows), C.int(taps), resetFlag, m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: gated short convolution failed (%d)", int(rc))
	}
	return nil
}

// SigmoidHeadGate multiplies each attention head by a sigmoid in place.
// A stride of one broadcasts a scalar. Wider rows end in headWidth logits.
func (m decodeRecorder) SigmoidHeadGate(attention, gates gpudecode.Buffer, headWidth, count, gateStride int) error {
	if m.r == nil || m.r.handle == nil || headWidth < 1 || count < 1 || count > math.MaxInt32/headWidth ||
		(gateStride != 1 && gateStride < headWidth) || count > math.MaxInt32/gateStride {
		return fmt.Errorf("metal: invalid attention head gate shape")
	}
	values, ok := attention.(*DeviceBuffer)
	if !ok || values == nil || values.handle == nil || values.bytes != 4 || values.n < count*headWidth {
		return fmt.Errorf("metal: invalid gated attention values")
	}
	weights, ok := gates.(*DeviceBuffer)
	if !ok || weights == nil || weights.handle == nil || weights.bytes != 4 || weights.n < count*gateStride {
		return fmt.Errorf("metal: invalid attention gate logits")
	}
	if err := initGatedLFM(); err != nil {
		return err
	}
	rc := C.mtl_record_sigmoid_head_gate(m.r.handle, values.handle, weights.handle,
		C.int(headWidth), C.int(count), C.int(gateStride), m.r.takeBarrier())
	runtime.KeepAlive(attention)
	runtime.KeepAlive(gates)
	if rc != 0 {
		return fmt.Errorf("metal: attention head gate failed (%d)", int(rc))
	}
	return nil
}

// UpdateLiquidWindow moves the retained KV tail and appends the current rows.
// Offsets and lengths are expressed in float32 elements.
func (m decodeRecorder) UpdateLiquidWindow(oldK, oldV, currentK, currentV, nextK, nextV gpudecode.Buffer,
	offset, retained, appended int,
) error {
	if m.r == nil || m.r.handle == nil || offset < 0 || retained < 0 || appended < 1 ||
		retained > math.MaxInt32-offset || retained > math.MaxInt32-appended {
		return fmt.Errorf("metal: invalid Liquid KV window geometry")
	}
	buffers := [...]gpudecode.Buffer{oldK, oldV, currentK, currentV, nextK, nextV}
	lengths := [...]int{offset + retained, offset + retained, appended, appended, retained + appended, retained + appended}
	var handles [len(buffers)]unsafe.Pointer
	for i, buffer := range buffers {
		b, ok := buffer.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < lengths[i] {
			return fmt.Errorf("metal: invalid Liquid window buffer %d", i)
		}
		handles[i] = b.handle
	}
	if handles[0] == handles[4] || handles[1] == handles[5] {
		return fmt.Errorf("metal: Liquid KV window requires disjoint source and destination caches")
	}
	if err := initGatedLFM(); err != nil {
		return err
	}
	rc := C.mtl_record_liquid_window(m.r.handle, handles[0], handles[1], handles[2], handles[3], handles[4], handles[5],
		C.int(offset), C.int(retained), C.int(appended), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: Liquid KV window update failed (%d)", int(rc))
	}
	return nil
}
