//go:build cuda && cgo && (linux || windows)

package cuda

// #include "cuda_bridge.h"
import "C"

import _ "embed"

//go:embed kernels/paged_decode_wide.cu
var pagedDecodeWideSource string

func init() {
	// NVRTC compiles this immutable source on first use of each specialization.
	// The CUDA bridge owns the C string for the lifetime of the process.
	C.cu_init_wide_paged_source(C.CString(pagedDecodeWideSource))
}

func supportedPagedHead(width int) bool {
	switch width {
	case 64, 80, 96, 128, 256:
		return true
	default:
		return false
	}
}
