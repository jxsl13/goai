//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend"
)

//go:embed kernels/shared_kv.metal
var sharedKVSource string

// SharedKV512 computes attention over 512-channel shared keys and values.
// Each row in indices contains a count followed by indices into window
// then blocks. The sink for each head participates only in normalization.
func (Backend) SharedKV512(out, q, window, blocks, sinks []float32, indices []uint32, stride int) error {
	const dim = 512
	heads := len(sinks)
	if heads == 0 || heads > 1024 || len(q) == 0 || len(q) > math.MaxInt32 || len(out) != len(q) || len(q)%(heads*dim) != 0 ||
		len(window) == 0 || len(window)%dim != 0 || len(blocks)%dim != 0 || len(window)+len(blocks) > math.MaxInt32 ||
		stride < 2 || stride > 1025 {
		return backend.ErrQuantUnsupported
	}
	rows := len(q) / (heads * dim)
	if len(indices) > math.MaxInt32 || len(indices) != rows*stride {
		return fmt.Errorf("metal: invalid shared KV table size")
	}
	keys := (len(window) + len(blocks)) / dim
	for i := range rows {
		row := indices[i*stride:][:stride]
		if row[0] == 0 || row[0] >= uint32(stride) {
			return fmt.Errorf("metal: invalid shared KV count")
		}
		for _, key := range row[1 : 1+row[0]] {
			if key >= uint32(keys) {
				return fmt.Errorf("metal: invalid shared KV index")
			}
		}
	}
	if !Available() || C.mtl_shared_kv_supported((*C.char)(unsafe.Pointer(unsafe.StringData(sharedKVSource))), C.size_t(len(sharedKVSource))) == 0 {
		return backend.ErrQuantUnsupported
	}
	rc := C.mtl_shared_kv((*C.float)(&q[0]), (*C.float)(&window[0]), C.size_t(4*len(window)),
		(*C.float)(unsafe.Pointer(unsafe.SliceData(blocks))), C.size_t(4*len(blocks)), (*C.uint32_t)(&indices[0]),
		(*C.float)(&sinks[0]), (*C.float)(&out[0]), C.uint32_t(rows), C.uint32_t(heads), C.uint32_t(stride))
	if rc != 0 {
		return fmt.Errorf("metal: shared KV attention failed (%d)", rc)
	}
	return nil
}
