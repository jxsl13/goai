//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"runtime"
	"runtime/cgo"
	"unsafe"
)

// shareMLX4Bank lets Metal read the immutable checkpoint allocation. A
// command buffer can outlive the decoder, so the Metal buffer's deallocator
// owns the pin until the last native reference goes away.
func shareMLX4Bank(data []byte) unsafe.Pointer {
	pin := new(runtime.Pinner)
	pin.Pin(&data[0])
	token := cgo.NewHandle(pin)
	buffer := C.mtl_share_mlx4_bank(unsafe.Pointer(&data[0]), C.size_t(len(data)), C.uintptr_t(token))
	if buffer == nil {
		token.Delete()
		pin.Unpin()
	}
	return buffer
}

//export goMetalReleaseMLX4Bank
func goMetalReleaseMLX4Bank(token C.uintptr_t) {
	h := cgo.Handle(token)
	h.Value().(*runtime.Pinner).Unpin()
	h.Delete()
}
