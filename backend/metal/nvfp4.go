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

//go:embed kernels/situ_experts.metal
var situExpertSource string

func init() {
	source := nvfp4Source + "\n" + situExpertSource
	C.mtl_set_nvfp4_source((*C.char)(unsafe.Pointer(unsafe.StringData(source))), C.size_t(len(source)))
}
