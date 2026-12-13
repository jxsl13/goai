//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import "runtime/cgo"

// WithDecodeResources scopes transient Metal and Foundation objects to a
// synchronous encoder call. Device buffers explicitly owned by Go outlive it.
func (Backend) WithDecodeResources(run func() error) error {
	scope := decodeResourceScope{run: run}
	handle := cgo.NewHandle(&scope)
	defer handle.Delete()
	C.mtl_with_decode_resource_scope(C.uintptr_t(handle))
	if scope.panicValue != nil {
		panic(scope.panicValue)
	}
	return scope.err
}

type decodeResourceScope struct {
	run        func() error
	err        error
	panicValue any
}

//export goMetalRunDecodeResourceScope
func goMetalRunDecodeResourceScope(handle C.uintptr_t) {
	scope := cgo.Handle(handle).Value().(*decodeResourceScope)
	defer func() { scope.panicValue = recover() }()
	scope.err = scope.run()
}
