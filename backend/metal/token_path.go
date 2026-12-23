//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/token_path.metal
var tokenPathSource string

func tokenPath() (*C.char, C.size_t) {
	return (*C.char)(unsafe.Pointer(unsafe.StringData(tokenPathSource))), C.size_t(len(tokenPathSource))
}

// GreedyToken records the choice of the earliest maximum of width logits. It
// writes the token ID as raw bits to element slot of tokens, so a later pass
// can read it with [decodeRecorder.GatherToken] before the host does.
func (m decodeRecorder) GreedyToken(logits, tokens gpudecode.Buffer, slot, width int) error {
	r, l, t := m.r, decodeBuffer(logits), decodeBuffer(tokens)
	if r == nil || r.handle == nil || l == nil || t == nil || l.handle == nil || t.handle == nil ||
		l.bytes != 4 || t.bytes != 4 || slot < 0 || slot >= t.n || width < 1 || width > l.n || width > math.MaxInt32 {
		return errors.New("metal: invalid greedy token buffers")
	}
	source, size := tokenPath()
	if rc := C.mtl_recorder_greedy_token(r.handle, source, size, l.handle, t.handle, C.int(slot), C.int(width), r.takeBarrier()); rc != 0 {
		return fmt.Errorf("metal: greedy token failed (%d)", int(rc))
	}
	return nil
}

// CanGatherToken reports whether GatherToken decodes rows of this table.
func (m decodeRecorder) CanGatherToken(table gpudecode.Weight) bool {
	w, ok := table.(*mappedDecodeWeight)
	return ok && w.handle != nil && (w.qt == 8 && w.k%32 == 0 || (w.qt == qtQ4_K || w.qt == qtQ6_K) && w.k%256 == 0)
}

// GatherToken records the decoding of one embedding row into out. The row is
// the token ID that GreedyToken wrote to element slot of tokens.
func (m decodeRecorder) GatherToken(table gpudecode.Weight, tokens gpudecode.Buffer, slot int, out gpudecode.Buffer, scale float32) error {
	r, t, o := m.r, decodeBuffer(tokens), decodeBuffer(out)
	if r == nil || r.handle == nil || !m.CanGatherToken(table) || t == nil || o == nil || t.handle == nil || o.handle == nil ||
		t.bytes != 4 || o.bytes != 4 || slot < 0 || slot >= t.n {
		return errors.New("metal: invalid token embedding buffers")
	}
	w := table.(*mappedDecodeWeight)
	if o.n < w.k {
		return errors.New("metal: token embedding output is too small")
	}
	source, size := tokenPath()
	if rc := C.mtl_recorder_gather_token(r.handle, source, size, w.handle, w.offset, C.int(w.qt), t.handle, C.int(slot),
		o.handle, C.int(w.k), C.float(scale), r.takeBarrier()); rc != 0 {
		return fmt.Errorf("metal: token embedding failed (%d)", int(rc))
	}
	return nil
}
