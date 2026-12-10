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
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/compact_kv.metal
var compactKVSource string

func init() {
	if Available() {
		C.mtl_set_compact_kv_source((*C.char)(unsafe.Pointer(unsafe.StringData(compactKVSource))), C.size_t(len(compactKVSource)))
	}
}

// The first plane holds n signed bytes. The second plane holds n/32
// half-precision scales.
type q8KVBuffer struct {
	*DeviceBuffer
	values int
}

func (b *q8KVBuffer) Len() int { return b.values }

// NewDecodeQ8KVBuffer allocates a Metal cache with n values in groups of 32.
func (Backend) NewDecodeQ8KVBuffer(n int) (gpudecode.Buffer, error) {
	if n <= 0 || n%32 != 0 || n > math.MaxInt32-n/16 {
		return nil, fmt.Errorf("metal: invalid Q8 KV value count %d", n)
	}
	if C.mtl_q8_kv_available() == 0 {
		return nil, fmt.Errorf("metal: Q8 KV attention unavailable")
	}
	b, err := newZeroDeviceBuffer(n+n/16, 1)
	if err != nil {
		return nil, err
	}
	return &q8KVBuffer{b, n}, nil
}

func (m decodeRecorder) PackQ8KVPair(kSrc gpudecode.Buffer, kOff, kStride int,
	vSrc gpudecode.Buffer, vOff, vStride int, kDst, vDst gpudecode.Buffer,
	dst, dstStride, rows, width int,
) error {
	k, okK := kDst.(*q8KVBuffer)
	v, okV := vDst.(*q8KVBuffer)
	x, okX := kSrc.(*DeviceBuffer)
	y, okY := vSrc.(*DeviceBuffer)
	if !okK || !okV || k == nil || v == nil || k.handle == nil || v.handle == nil || k.values != v.values ||
		!okX || !okY || x == nil || y == nil || x.handle == nil || y.handle == nil || x.bytes != 4 || y.bytes != 4 ||
		m.r == nil || m.r.handle == nil ||
		rows <= 0 || width <= 0 || width%32 != 0 || dst < 0 || dst%32 != 0 || dstStride%32 != 0 ||
		!fitsQ8Rows(kOff, kStride, rows, width, x.Len()) ||
		!fitsQ8Rows(vOff, vStride, rows, width, y.Len()) ||
		!fitsQ8Rows(dst, dstStride, rows, width, k.values) {
		return fmt.Errorf("metal: invalid Q8 KV append")
	}
	code := C.mtl_recorder_pack_q8_kv(m.r.handle, x.handle, y.handle, k.handle, v.handle,
		C.int(kOff), C.int(kStride), C.int(vOff), C.int(vStride), C.int(dst), C.int(dstStride),
		C.int(rows), C.int(width), C.int(k.values), m.r.takeBarrier())
	if code != 0 {
		return fmt.Errorf("metal: Q8 KV append failed (%d)", int(code))
	}
	return nil
}

func fitsQ8Rows(offset, stride, rows, width, capacity int) bool {
	return offset >= 0 && stride >= width && width <= capacity && offset <= capacity-width &&
		(rows-1) <= (capacity-width-offset)/stride
}

func (m decodeRecorder) MHAQ8KV(q, key, value, out gpudecode.Buffer, sq, sk, heads, kvHeads, dk int, scale float32) error {
	k, okK := key.(*q8KVBuffer)
	v, okV := value.(*q8KVBuffer)
	x, okX := q.(*DeviceBuffer)
	y, okY := out.(*DeviceBuffer)
	if !okK || !okV || k == nil || v == nil || k.handle == nil || v.handle == nil || k.values != v.values ||
		!okX || !okY || x == nil || y == nil || x.handle == nil || y.handle == nil || x.bytes != 4 || y.bytes != 4 ||
		m.r == nil || m.r.handle == nil ||
		sq <= 0 || sk < sq || heads <= 0 || kvHeads <= 0 || heads%kvHeads != 0 ||
		!compactKVHead(dk) || k.values/dk/kvHeads < sk || x.Len()/dk/heads < sq || y.Len()/dk/heads < sq {
		return fmt.Errorf("metal: invalid Q8 KV attention")
	}
	code := C.mtl_recorder_mha_q8_kv(m.r.handle, x.handle, k.handle, v.handle, y.handle,
		C.int(sq), C.int(sk), C.int(heads), C.int(kvHeads), C.int(dk), C.int(k.values), C.float(scale), m.r.takeBarrier())
	if code != 0 {
		return fmt.Errorf("metal: Q8 KV attention failed (%d)", int(code))
	}
	return nil
}

func compactKVHead(dk int) bool {
	switch dk {
	case 64, 96, 128, 256:
		return true
	}
	return false
}
