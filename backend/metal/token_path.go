//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"runtime"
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

// tokenTable is a weight whose rows a recorder can decode into embeddings.
type tokenTable struct {
	handle        unsafe.Pointer
	offset        C.size_t
	width, format int
}

func tokenTableOf(weight gpudecode.Weight) (tokenTable, bool) {
	var t tokenTable
	switch w := weight.(type) {
	case *mappedDecodeWeight:
		if w != nil {
			t = tokenTable{w.handle, w.offset, w.k, int(w.qt)}
		}
	case *ResidentQWeight:
		if w != nil {
			t = tokenTable{w.handle, w.offset, w.k, int(w.qt)}
		}
	}
	block := 256
	switch uint32(t.format) {
	case qtQ8_0:
		block = 32
	case qtQ4_K, qtQ6_K:
	default:
		return t, false
	}
	return t, t.handle != nil && t.width > 0 && t.width%block == 0
}

// CanGatherToken reports whether GatherToken can decode rows of this table
// into embeddings of the given width.
func (decodeRecorder) CanGatherToken(table gpudecode.Weight, width int) bool {
	t, ok := tokenTableOf(table)
	return ok && t.width == width
}

// GatherToken records the decoding of one embedding row into out. The row is
// the token ID that GreedyToken wrote to element slot of tokens.
func (m decodeRecorder) GatherToken(table gpudecode.Weight, tokens gpudecode.Buffer, slot int, out gpudecode.Buffer, scale float32) error {
	r, t, o := m.r, decodeBuffer(tokens), decodeBuffer(out)
	w, ok := tokenTableOf(table)
	if r == nil || r.handle == nil || !ok || t == nil || o == nil || t.handle == nil || o.handle == nil ||
		t.bytes != 4 || o.bytes != 4 || slot < 0 || slot >= t.n || o.n < w.width {
		return errors.New("metal: invalid token embedding buffers")
	}
	source, size := tokenPath()
	rc := C.mtl_recorder_gather_token(r.handle, source, size, w.handle, w.offset, C.int(w.format), t.handle, C.int(slot),
		o.handle, C.int(w.width), C.float(scale), r.takeBarrier())
	runtime.KeepAlive(table)
	if rc != 0 {
		return fmt.Errorf("metal: token embedding failed (%d)", int(rc))
	}
	return nil
}
