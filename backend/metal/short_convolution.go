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

//go:embed kernels/short_convolution.metal
var shortConvolutionSource string

var initShortConvolution = sync.OnceValue(func() error {
	rc := C.mtl_init_short_convolution((*C.char)(unsafe.Pointer(unsafe.StringData(shortConvolutionSource))), C.size_t(len(shortConvolutionSource)))
	if rc != 0 {
		return fmt.Errorf("metal: initialize gated short convolution (%d)", int(rc))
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
	if err := initShortConvolution(); err != nil {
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
