//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"unsafe"
)

//go:embed kernels/nvfp4.metal
var nvfp4Source string

func init() {
	C.mtl_set_nvfp4_source((*C.char)(unsafe.Pointer(unsafe.StringData(nvfp4Source))), C.size_t(len(nvfp4Source)))
}
