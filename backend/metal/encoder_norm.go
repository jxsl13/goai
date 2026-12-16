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

//go:embed kernels/encoder_norm.metal
var encoderNormSource string

func init() {
	if Available() {
		C.mtl_set_encoder_norm_source((*C.char)(unsafe.Pointer(unsafe.StringData(encoderNormSource))), C.size_t(len(encoderNormSource)))
	}
}

func (m decodeRecorder) SupportsEncoderNorm() bool {
	return m.r != nil && m.r.handle != nil && C.mtl_encoder_norm_available() != 0
}

func encoderNormBuffer(b gpudecode.Buffer, n int) *DeviceBuffer {
	d, ok := b.(*DeviceBuffer)
	if !ok || d == nil || d.handle == nil || d.bytes != 4 || d.n < n {
		return nil
	}
	return d
}

// HeadNormRoPE normalizes and rotates separate, contiguous Q and K heads.
func (m decodeRecorder) HeadNormRoPE(q, k, qGain, kGain, inv gpudecode.Buffer, rows, heads, kvHeads, dim int, eps float32) error {
	if m.r == nil || m.r.handle == nil || rows < 1 || heads < 1 || kvHeads < 1 || dim < 64 || dim > 256 || dim%64 != 0 || rows > math.MaxInt32/dim/max(heads, kvHeads) {
		return fmt.Errorf("metal: invalid head norm rotary shape")
	}
	x, y := encoderNormBuffer(q, rows*heads*dim), encoderNormBuffer(k, rows*kvHeads*dim)
	g, h, f := encoderNormBuffer(qGain, dim), encoderNormBuffer(kGain, dim), encoderNormBuffer(inv, dim/2)
	if x == nil || y == nil || g == nil || h == nil || f == nil || x == y || x == g || x == h || x == f || y == g || y == h || y == f {
		return fmt.Errorf("metal: invalid head norm rotary buffer")
	}
	rc := C.mtl_recorder_head_norm_rope(m.r.handle, x.handle, y.handle, g.handle, h.handle, f.handle, C.int(rows), C.int(heads), C.int(kvHeads), C.int(dim), C.float(eps), m.r.takeBarrier())
	runtime.KeepAlive([...]*DeviceBuffer{x, y, g, h, f})
	if rc != 0 {
		return fmt.Errorf("metal: head norm rotary failed (%d)", rc)
	}
	return nil
}

// SandwichNorm adds a normalized update to the residual, then normalizes
// the new residual for the next projection.
func (m decodeRecorder) SandwichNorm(residual, update, post, pre, out gpudecode.Buffer, rows, dim int, eps float32) error {
	if m.r == nil || m.r.handle == nil || rows < 1 || dim < 256 || dim > 1024 || dim%256 != 0 || rows > math.MaxInt32/dim {
		return fmt.Errorf("metal: invalid sandwich norm shape")
	}
	n := rows * dim
	x, u, y := encoderNormBuffer(residual, n), encoderNormBuffer(update, n), encoderNormBuffer(out, n)
	g, h := encoderNormBuffer(post, dim), encoderNormBuffer(pre, dim)
	if x == nil || u == nil || g == nil || h == nil || y == nil || x == y || x == u || x == g || x == h || y == u || y == g || y == h {
		return fmt.Errorf("metal: invalid sandwich norm buffer")
	}
	rc := C.mtl_recorder_sandwich_norm(m.r.handle, x.handle, u.handle, g.handle, h.handle, y.handle, C.int(rows), C.int(dim), C.float(eps), m.r.takeBarrier())
	runtime.KeepAlive([...]*DeviceBuffer{x, u, g, h, y})
	if rc != 0 {
		return fmt.Errorf("metal: sandwich norm failed (%d)", rc)
	}
	return nil
}
