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

// NativeMLAFullKeys reports whether both products in the M2 Pro compact
// F16 whole-key path use native compute kernels for these query and key counts.
func (m decodeRecorder) NativeMLAFullKeys(rows, keys int) bool {
	return keys >= C.MTLMLAShortKeyMin && keys <= C.MTLMLAFullKeyMax && C.mtl_mla_full_key_products(C.int(rows), C.int(keys)) != 0
}

// StreamMLAPrefill reconstructs one tile of per-head K/V at a time from the
// compact DeepSeek-V2-Lite cache. An unavailable pipeline leaves the recorder untouched.
func (m decodeRecorder) StreamMLAPrefill(q, compressed, latent, wk, wv, inv, cache, queries, out gpudecode.Buffer,
	rows, pos int, divisor, scale float32) (bool, error) {
	inputs := [...]*DeviceBuffer{decodeBuffer(q), decodeBuffer(compressed), decodeBuffer(latent), decodeBuffer(wk),
		decodeBuffer(wv), decodeBuffer(inv), decodeBuffer(queries), decodeBuffer(out)}
	if err := m.r.checkMLABuffers(inputs[:]); err != nil {
		return false, err
	}
	kv := decodeBuffer(cache)
	if kv == nil || kv.handle == nil || kv.bytes != 2 || rows < 1 || pos < 0 || pos > math.MaxInt32-rows ||
		!(divisor > 0) || math.IsInf(float64(divisor), 0) || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return false, fmt.Errorf("metal: invalid streamed MLA cache or geometry")
	}
	const heads, rank, nope, rope = 16, 512, 128, 64
	const width = rank + rope
	if inputs[0].n/rows < heads*(nope+rope) || inputs[1].n/rows < width || inputs[2].n/rows < rank ||
		inputs[3].n < heads*nope*rank || inputs[4].n < heads*rank*nope || inputs[5].n < rope/2 ||
		inputs[6].n/rows < heads*(nope+rope) || inputs[7].n/rows < heads*nope || kv.n/(pos+rows) < width {
		return false, fmt.Errorf("metal: streamed MLA buffers are too small")
	}
	rc := C.mtl_mla_stream_prefill(m.r.handle, inputs[0].handle, inputs[1].handle, inputs[2].handle, inputs[3].handle,
		inputs[4].handle, inputs[5].handle, kv.handle, inputs[6].handle, inputs[7].handle, C.int(rows), C.int(pos), C.float(divisor), C.float(scale))
	runtime.KeepAlive(inputs)
	runtime.KeepAlive(kv)
	if rc == 1 {
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: streamed MLA prefill failed (%d)", rc)
	}
	m.r.pendingBarrier = true
	return true, nil
}
