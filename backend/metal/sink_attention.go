//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// MHAWithSinksF16KV records causal attention with one learned zero-value
// sink logit per query head. A window of zero includes all visible keys.
func (m decodeRecorder) MHAWithSinksF16KV(q, k, v, sinks, out gpudecode.Buffer,
	sq, sk, heads, kvHeads, dim, window int, scale float32) error {
	if m.r == nil || m.r.handle == nil || !compactKVHead(dim) || sq < 1 || sq > sk ||
		heads < 1 || kvHeads < 1 || heads%kvHeads != 0 || heads > math.MaxInt32/dim ||
		sk > math.MaxInt32 || window < 0 || window > math.MaxInt32 ||
		sq > math.MaxInt32/(heads*dim) || sk > math.MaxInt32/(kvHeads*dim) {
		return fmt.Errorf("metal: invalid sink-attention geometry")
	}
	var buffers [5]*DeviceBuffer
	for i, input := range [...]struct {
		b        gpudecode.Buffer
		n, bytes int
	}{
		{q, sq * heads * dim, 4}, {k, sk * kvHeads * dim, 2}, {v, sk * kvHeads * dim, 2},
		{sinks, heads, 4}, {out, sq * heads * dim, 4},
	} {
		b, ok := input.b.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.n < input.n || b.bytes != input.bytes {
			return fmt.Errorf("metal: invalid sink-attention buffer %d", i)
		}
		buffers[i] = b
	}
	rc := C.mtl_recorder_mha_f16_kv_sinks(m.r.handle, buffers[0].handle, buffers[1].handle,
		buffers[2].handle, buffers[3].handle, buffers[4].handle, C.int(sq), C.int(sk),
		C.int(heads), C.int(kvHeads), C.int(dim), C.int(window), C.float(scale), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: sink attention failed (%d)", int(rc))
	}
	return nil
}
