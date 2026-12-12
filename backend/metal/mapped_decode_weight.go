//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
)

type mappedDecodeWeight struct {
	handle unsafe.Pointer
	offset C.size_t
	k, n   int
	qt     uint32
	model  *gguf.RawFileHandle
}

func (w *mappedDecodeWeight) Close() error {
	if w.handle != nil {
		C.mtl_qweight_free(w.handle)
		w.handle = nil
		w.model = nil
	}
	return nil
}

// MapDecodeWeight maps Metal-supported Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q8_0
// and BF16 projections from GGUF.
// Keep model open until the weight and its recorded work are released.
func (Backend) MapDecodeWeight(model *gguf.RawFileHandle, name string) (gpudecode.Weight, error) {
	if model == nil || model.RawFile == nil {
		return nil, backend.ErrQuantUnsupported
	}
	w := model.Tensors[name]
	if len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[1] <= 0 || w.Shape[0] > math.MaxInt32 || w.Shape[1] > math.MaxInt32 ||
		(w.GGType != qtQ4_K && w.GGType != qtQ5_K && w.GGType != qtQ6_K && w.GGType != qtQ5_0 && w.GGType != qtQ5_1 && w.GGType != qtQ8_0 && w.GGType != qtBF16) ||
		w.GatherRowsF32(nil, nil) != nil {
		return nil, backend.ErrQuantUnsupported
	}
	pages, offset, ok := model.MappedTensorPages(name)
	if !ok || offset%16 != 0 {
		return nil, backend.ErrQuantUnsupported
	}
	handle := C.mtl_map_weight_pages(unsafe.Pointer(&pages[0]), C.size_t(len(pages)))
	if handle == nil {
		return nil, backend.ErrQuantUnsupported
	}
	return &mappedDecodeWeight{handle: handle, offset: C.size_t(offset), k: w.Shape[1], n: w.Shape[0], qt: w.GGType, model: model}, nil
}
