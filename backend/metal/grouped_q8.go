//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

type groupedQ8 struct {
	*mappedDecodeWeight
	width int
}

// MapGroupedQ8 maps stacked Q8_0 matrices for prompt projection. Each
// group consumes a consecutive slice of every input row. Keep raw open
// until Close. Unsupported layouts return backend.ErrQuantUnsupported.
func (dev Backend) MapGroupedQ8(raw *gguf.RawFileHandle, name string, groups int) (backend.ResidentWeight, error) {
	if raw == nil || raw.RawFile == nil || groups < 1 || !Available() {
		return nil, backend.ErrQuantUnsupported
	}
	w := raw.Tensors[name]
	if w.GGType != qtQ8_0 || len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[0]%groups != 0 ||
		w.Shape[0]/groups%8 != 0 || w.Shape[1] <= 0 || w.Shape[1]%32 != 0 || w.Shape[1] > math.MaxInt32/groups {
		return nil, backend.ErrQuantUnsupported
	}
	limit, used, _, ok := MemoryBudget()
	if !ok || int64(len(w.Data)) > limit-used || C.mtl_grouped_q8_supported() == 0 {
		return nil, backend.ErrQuantUnsupported
	}
	mapped, err := dev.MapDecodeWeight(raw, name)
	if err != nil {
		return nil, err
	}
	return &groupedQ8{mapped.(*mappedDecodeWeight), w.Shape[1] * groups}, nil
}

func (w *groupedQ8) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	if w.handle == nil || x == nil || x.Ndim() != 2 || x.Shape()[1] != w.width || x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU {
		return nil, backend.ErrQuantUnsupported
	}
	m := x.Shape()[0]
	if m < 1 || m > math.MaxInt32/max(w.n, w.width) {
		return nil, backend.ErrQuantUnsupported
	}
	x = x.Contiguous()
	y := tensor.New(tensor.F32, tensor.Shape{m, w.n})
	rc := C.mtl_grouped_q8(w.handle, w.offset, (*C.float)(&x.Storage().F32()[x.Offset()]), (*C.float)(&y.Storage().F32()[0]),
		C.uint32_t(m), C.uint32_t(w.k), C.uint32_t(w.n), C.uint32_t(w.width))
	runtime.KeepAlive(w)
	if rc != 0 {
		return nil, fmt.Errorf("metal: grouped Q8 projection failed (%d)", rc)
	}
	return y, nil
}
