//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// PagedF16KVAvailable reports whether the device can access KV slabs through
// a Metal argument buffer.
func (Backend) PagedF16KVAvailable() bool { return C.mtl_paged_f16kv_available() != 0 }

func (m decodeRecorder) RecordPagedAttentionF16KV(q, k, v, inv, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	if heads < 1 || outputRows < 1 || outputRows > len(states)/2 {
		return fmt.Errorf("metal: invalid paged attention geometry")
	}
	return m.recordPagedKV(q, k, v, inv, out, table, slabs, states, outputRows, heads, kvHeads, dk, rotaryDim,
		qStride, kvStride, kOff, vOff, tableStride, window, posDiv, scale, rotaryGain, interleaved, tiledPrefill, pagedF16)
}

// RecordPagedAttentionQ8KV is [decodeRecorder.RecordPagedAttentionF16KV]
// for slabs from [Backend.NewDecodePagedQ8KVBuffer]. Each appended row is
// quantized to signed bytes with one binary16 scale per 32 channels.
func (m decodeRecorder) RecordPagedAttentionQ8KV(q, k, v, inv, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	if heads < 1 || outputRows < 1 || outputRows > len(states)/2 {
		return fmt.Errorf("metal: invalid paged attention geometry")
	}
	return m.recordPagedKV(q, k, v, inv, out, table, slabs, states, outputRows, heads, kvHeads, dk, rotaryDim,
		qStride, kvStride, kOff, vOff, tableStride, window, posDiv, scale, rotaryGain, interleaved, tiledPrefill, pagedQ8)
}

// RecordPagedAttentionQ8Q4KV is [decodeRecorder.RecordPagedAttentionQ8KV]
// for slab pairs whose values come from [Backend.NewDecodePagedQ4ValueBuffer].
// Each group of 32 value channels is stored as four-bit steps between its
// own minimum and maximum.
func (m decodeRecorder) RecordPagedAttentionQ8Q4KV(q, k, v, inv, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	if heads < 1 || outputRows < 1 || outputRows > len(states)/2 {
		return fmt.Errorf("metal: invalid paged attention geometry")
	}
	return m.recordPagedKV(q, k, v, inv, out, table, slabs, states, outputRows, heads, kvHeads, dk, rotaryDim,
		qStride, kvStride, kOff, vOff, tableStride, window, posDiv, scale, rotaryGain, interleaved, tiledPrefill, pagedQ8Q4)
}

// RecordPagedKVQ8 is [decodeRecorder.RecordPagedKVF16] for paged Q8 slabs.
func (m decodeRecorder) RecordPagedKVQ8(k, v, inv, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error {
	return m.recordPagedKV(nil, k, v, inv, nil, table, slabs, states, 0, 0, kvHeads, dk, rotaryDim,
		0, kvStride, kOff, vOff, tableStride, 0, posDiv, 0, rotaryGain, interleaved, false, pagedQ8)
}

// RecordPagedKVQ8Q4 is [decodeRecorder.RecordPagedKVQ8] for slab pairs with
// four-bit values.
func (m decodeRecorder) RecordPagedKVQ8Q4(k, v, inv, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error {
	return m.recordPagedKV(nil, k, v, inv, nil, table, slabs, states, 0, 0, kvHeads, dk, rotaryDim,
		0, kvStride, kOff, vOff, tableStride, 0, posDiv, 0, rotaryGain, interleaved, false, pagedQ8Q4)
}

// pagedKVStorage selects the page format of a slab pair. The values are
// shared with mtl_recorder_paged_batch_attn.
type pagedKVStorage int

const (
	pagedF16  pagedKVStorage = iota
	pagedQ8                  // keys and values as signed bytes
	pagedQ8Q4                // keys as signed bytes, values in four bits
)

// pagedQ8KVPageBytes is the size of one paged Q8 page per K or V slab: 32
// token rows of signed bytes followed by one binary16 scale per 32 bytes.
func pagedQ8KVPageBytes(kvDim int) int { return 34 * kvDim }

// pagedQ4ValuePageBytes is the size of one page of four-bit values: 32 token
// rows of codes followed by a binary16 step and minimum per 32 values.
func pagedQ4ValuePageBytes(kvDim int) int { return 20 * kvDim }

// NewDecodePagedQ8KVBuffer allocates a zeroed paged Q8 slab for n values.
// n must be a whole number of 32-token pages of a 32-aligned row width.
func (Backend) NewDecodePagedQ8KVBuffer(n int) (gpudecode.Buffer, error) {
	if n <= 0 || n%1024 != 0 || n > math.MaxInt32-n/16 {
		return nil, fmt.Errorf("metal: invalid paged Q8 KV value count %d", n)
	}
	b, err := newZeroDeviceBuffer(n+n/16, 1)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// NewDecodePagedQ4ValueBuffer allocates a zeroed slab of n paged four-bit
// values, with the same constraints on n as [Backend.NewDecodePagedQ8KVBuffer].
func (Backend) NewDecodePagedQ4ValueBuffer(n int) (gpudecode.Buffer, error) {
	if n <= 0 || n%1024 != 0 || n > math.MaxInt32 {
		return nil, fmt.Errorf("metal: invalid paged Q4 value count %d", n)
	}
	b, err := newZeroDeviceBuffer(n/2+n/8, 1)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// RecordPagedKVF16 rotates and appends keys and values without computing
// attention. Strides and offsets are in float32 elements, including when
// both inputs refer to the same packed QKV projection.
func (m decodeRecorder) RecordPagedKVF16(k, v, inv, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error {
	return m.recordPagedKV(nil, k, v, inv, nil, table, slabs, states, 0, 0, kvHeads, dk, rotaryDim,
		0, kvStride, kOff, vOff, tableStride, 0, posDiv, 0, rotaryGain, interleaved, false, pagedF16)
}

func (m decodeRecorder) recordPagedKV(q, k, v, inv, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32,
	outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32,
	interleaved, tiledPrefill bool, storage pagedKVStorage) error {
	rows := len(states) / 2
	r := m.r
	if r == nil || r.handle == nil || len(states)%2 != 0 || rows < 1 || rows > 2048 || tableStride < 1 || tableStride > math.MaxInt32 || window < 0 || window > math.MaxInt32 ||
		!compactKVHead(dk) || rotaryDim < 2 || rotaryDim > dk || rotaryDim%2 != 0 || kvHeads < 1 || kvHeads > math.MaxInt32/dk ||
		heads > math.MaxInt32/dk || heads%kvHeads != 0 || len(slabs) == 0 || len(slabs)%2 != 0 {
		return fmt.Errorf("metal: invalid paged attention geometry")
	}
	qDim, kvDim := heads*dk, kvHeads*dk
	kb, vb, ib, tb := decodeBuffer(k), decodeBuffer(v), decodeBuffer(inv), decodeBuffer(table)
	for _, b := range []*DeviceBuffer{kb, vb, ib, tb} {
		if b == nil || b.handle == nil || b.bytes != 4 {
			return fmt.Errorf("metal: paged KV requires live four-byte inputs")
		}
	}
	if kvStride < kvDim || kvStride > math.MaxInt32 || kOff < 0 || kOff > kvStride-kvDim ||
		vOff < 0 || vOff > kvStride-kvDim || kb.n/rows < kvStride || vb.n/rows < kvStride || ib.n < rotaryDim/2 {
		return fmt.Errorf("metal: invalid paged KV buffers")
	}
	var query, output unsafe.Pointer
	if heads != 0 {
		qb, ob := decodeBuffer(q), decodeBuffer(out)
		if qb == nil || qb.handle == nil || qb.bytes != 4 || ob == nil || ob.handle == nil || ob.bytes != 4 ||
			qStride < qDim || qStride > math.MaxInt32 || qb.n/rows < qStride || ob.n/outputRows < qDim {
			return fmt.Errorf("metal: invalid paged attention query or output buffer")
		}
		query, output = qb.handle, ob.handle
	}
	maxKeys := 0
	for i := range rows {
		slot, keys := int(states[2*i]), int(states[2*i+1])+1
		if slot >= tb.n/tableStride || (keys-1)/32 >= tableStride {
			return fmt.Errorf("metal: paged attention sequence exceeds its table")
		}
		if i < outputRows {
			maxKeys = max(maxKeys, keys)
		}
	}
	// The bridge copies GPU addresses into the command before returning.
	r.slabHandles = slices.Grow(r.slabHandles[:0], len(slabs))[:len(slabs)]
	addresses := r.slabHandles
	pages, elem := [2]int{32 * kvDim, 32 * kvDim}, 2
	if storage != pagedF16 {
		pages, elem = [2]int{pagedQ8KVPageBytes(kvDim), pagedQ8KVPageBytes(kvDim)}, 1
	}
	if storage == pagedQ8Q4 {
		pages[1] = pagedQ4ValuePageBytes(kvDim)
	}
	for i, slab := range slabs {
		b, page := decodeBuffer(slab), pages[i%2]
		if b == nil || b.handle == nil || b.bytes != elem || b.n/page < 1 || b.n%page != 0 {
			return fmt.Errorf("metal: invalid paged attention slab")
		}
		addresses[i] = C.uintptr_t(uintptr(b.handle))
	}
	rc := C.mtl_recorder_paged_batch_attn(r.handle, query, kb.handle, vb.handle, ib.handle, output, tb.handle,
		&addresses[0], C.int(len(addresses)/2), (*C.uint32_t)(unsafe.Pointer(&states[0])), C.int(rows), C.int(outputRows), C.int(maxKeys),
		C.int(heads), C.int(kvHeads), C.int(dk), C.int(rotaryDim), C.int(qStride), C.int(kvStride), C.int(kOff), C.int(vOff),
		C.int(tableStride), C.int(window), C.float(posDiv), C.float(scale), C.float(rotaryGain), boolToCInt(interleaved), boolToCInt(tiledPrefill), C.int(storage), r.takeBarrier())
	runtime.KeepAlive(slabs)
	runtime.KeepAlive([...]gpudecode.Buffer{q, k, v, inv, out, table})
	if rc != 0 {
		return fmt.Errorf("metal: paged KV attention failed (%d)", int(rc))
	}
	return nil
}

// PagedMLADecode appends and attends to DeepSeek-V2-Lite rows at their per-slot positions.
// A false result leaves the caller free to use the general latent path.
func (m decodeRecorder) PagedMLADecode(q, compressed, latent, weights, inv, queries, out, table gpudecode.Buffer,
	slabs []gpudecode.Buffer, states []uint32, stride int, posDiv, scale float32) (bool, error) {
	rows := len(states) / 2
	r := m.r
	if rows == 0 || rows > 512 || len(states)%2 != 0 || stride < 1 || stride > math.MaxInt32 || len(slabs) == 0 || len(slabs) > 128 || r == nil || r.handle == nil {
		return false, nil
	}
	inputs := [...]gpudecode.Buffer{q, compressed, latent, weights, inv, queries, out, table}
	sizes := [...]int{rows * 16 * 192, rows * 576, rows * 512, 16 * 128 * 512, 32, rows * 16 * 576, rows * 16 * 512, stride}
	var handles [8]unsafe.Pointer
	for i, v := range inputs {
		b, ok := v.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] {
			return false, fmt.Errorf("metal: invalid MLA input %d", i)
		}
		handles[i] = b.handle
	}
	maxKeys := 0
	for i := range rows {
		slot, pos := int(states[2*i]), int(states[2*i+1])
		if slot >= decodeBuffer(table).n/stride || pos/32 >= stride || pos >= math.MaxInt32 {
			return false, fmt.Errorf("metal: MLA state exceeds page table")
		}
		maxKeys = max(maxKeys, pos+1)
	}
	r.slabHandles = slices.Grow(r.slabHandles[:0], len(slabs))[:len(slabs)]
	for i, slab := range slabs {
		b, ok := slab.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 2 || b.n == 0 || b.n%(32*576) != 0 {
			return false, fmt.Errorf("metal: invalid MLA cache slab")
		}
		r.slabHandles[i] = C.uintptr_t(uintptr(b.handle))
	}
	rc := C.mtl_recorder_paged_mla(r.handle, handles[0], handles[1], handles[2], handles[3], handles[4], handles[5], handles[6], handles[7],
		&r.slabHandles[0], C.int(len(slabs)), (*C.uint32_t)(unsafe.Pointer(&states[0])), C.int(rows), C.int(maxKeys), C.int(stride), C.float(posDiv), C.float(scale))
	runtime.KeepAlive(inputs)
	runtime.KeepAlive(slabs)
	if rc == 1 {
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: paged MLA decode failed (%d)", rc)
	}
	r.pendingBarrier = false
	return true, nil
}
