//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// TouchDecodeResources reads one byte of each buffer and weight on the GPU.
// An idle Mac drops the GPU mappings of a model, which delays the next request,
// so a server can call this twice a second to keep them. Weights of other
// backends are ignored. It returns [errors.ErrUnsupported] before macOS 13.
func (Backend) TouchDecodeResources(buffers []gpudecode.Buffer, weights []gpudecode.Weight) error {
	handles := resourceHandles(buffers, weights)
	if len(handles) == 0 {
		return nil
	}
	rc := C.mtl_touch_buffers(&handles[0], C.int(len(handles)))
	runtime.KeepAlive(buffers)
	runtime.KeepAlive(weights)
	switch {
	case rc == 1:
		return fmt.Errorf("metal: touching buffers: %w", errors.ErrUnsupported)
	case rc != 0:
		return fmt.Errorf("metal: touching %d buffers failed (rc=%d)", len(handles), int(rc))
	}
	return nil
}

func resourceHandles(buffers []gpudecode.Buffer, weights []gpudecode.Weight) []unsafe.Pointer {
	handles := make([]unsafe.Pointer, 0, len(buffers)+len(weights))
	add := func(list ...unsafe.Pointer) {
		for _, handle := range list {
			if handle != nil {
				handles = append(handles, handle)
			}
		}
	}
	for _, b := range buffers {
		if b, ok := b.(*DeviceBuffer); ok && b != nil {
			add(b.handle)
		}
	}
	for _, w := range weights {
		switch w := w.(type) {
		case *ResidentQWeight:
			add(w.handle)
		case *ResidentQGroup: // its segments are listed on their own
			add(w.handle)
		case *mappedDecodeWeight:
			add(w.handle)
		case *headScreen:
			add(w.plane)
		case *streamedExperts:
			add(w.bank.weights)
		case *residentMoE:
			add(w.handles[:]...)
		case *residentSiTUExperts:
			for _, bank := range []*ResidentQWeight{w.gateUp, w.down} {
				if bank != nil {
					add(bank.handle)
				}
			}
			if w.parameters != nil {
				add(w.parameters.handle)
			}
		}
	}
	return handles
}
