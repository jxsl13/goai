//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// PagedF16KVAvailable reports whether the device can access KV slabs through
// a Metal argument buffer.
func (Backend) PagedF16KVAvailable() bool { return C.mtl_paged_f16kv_available() != 0 }

func (m decodeRecorder) RecordPagedAttentionF16KV(q, k, v, inv, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	rows := len(states) / 2
	r := m.r
	if r == nil || r.handle == nil || len(states)%2 != 0 || rows < 1 || rows > 2048 || tableStride < 1 || tableStride > math.MaxInt32 || window < 0 || window > math.MaxInt32 ||
		!compactKVHead(dk) || rotaryDim < 2 || rotaryDim > dk || rotaryDim%2 != 0 || kvHeads < 1 || heads < 1 ||
		heads > math.MaxInt32/dk || heads%kvHeads != 0 || len(slabs) == 0 || len(slabs)%2 != 0 {
		return fmt.Errorf("metal: invalid paged attention geometry")
	}
	qDim, kvDim := heads*dk, kvHeads*dk
	qb, kb, vb := decodeBuffer(q), decodeBuffer(k), decodeBuffer(v)
	ib, ob, tb := decodeBuffer(inv), decodeBuffer(out), decodeBuffer(table)
	for _, b := range []*DeviceBuffer{qb, kb, vb, ib, ob, tb} {
		if b == nil || b.handle == nil || b.bytes != 4 {
			return fmt.Errorf("metal: paged attention requires live four-byte inputs")
		}
	}
	if qStride < qDim || qStride > math.MaxInt32 || kvStride < kvDim || kvStride > math.MaxInt32 ||
		kOff < 0 || kOff > kvStride-kvDim || vOff < 0 || vOff > kvStride-kvDim ||
		qb.n/rows < qStride || kb.n/rows < kvStride || vb.n/rows < kvStride || ob.n/rows < qDim || ib.n < rotaryDim/2 {
		return fmt.Errorf("metal: invalid paged attention buffers")
	}
	maxKeys := 0
	for i := range rows {
		slot, keys := int(states[2*i]), int(states[2*i+1])+1
		if slot >= tb.n/tableStride || (keys-1)/32 >= tableStride {
			return fmt.Errorf("metal: paged attention sequence exceeds its table")
		}
		maxKeys = max(maxKeys, keys)
	}
	addresses := make([]C.uintptr_t, len(slabs))
	for i, slab := range slabs {
		b := decodeBuffer(slab)
		if b == nil || b.handle == nil || b.bytes != 2 || b.n/(32*kvDim) < 1 || b.n%(32*kvDim) != 0 {
			return fmt.Errorf("metal: invalid paged attention slab")
		}
		addresses[i] = C.uintptr_t(uintptr(b.handle))
	}
	rc := C.mtl_recorder_paged_batch_attn(r.handle, qb.handle, kb.handle, vb.handle, ib.handle, ob.handle, tb.handle,
		&addresses[0], C.int(len(addresses)/2), (*C.uint32_t)(unsafe.Pointer(&states[0])), C.int(rows), C.int(maxKeys),
		C.int(heads), C.int(kvHeads), C.int(dk), C.int(rotaryDim), C.int(qStride), C.int(kvStride), C.int(kOff), C.int(vOff),
		C.int(tableStride), C.int(window), C.float(posDiv), C.float(scale), C.float(rotaryGain), boolToCInt(interleaved), boolToCInt(tiledPrefill), r.takeBarrier())
	runtime.KeepAlive(slabs)
	runtime.KeepAlive([...]gpudecode.Buffer{q, k, v, inv, out, table})
	if rc != 0 {
		return fmt.Errorf("metal: paged f16 attention failed (%d)", int(rc))
	}
	return nil
}
