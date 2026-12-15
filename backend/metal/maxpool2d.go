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
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

//go:embed kernels/maxpool2d.metal
var maxPool2dSource string

func init() {
	if Available() {
		C.mtl_set_maxpool2d_source((*C.char)(unsafe.Pointer(unsafe.StringData(maxPool2dSource))), C.size_t(len(maxPool2dSource)))
	}
}

func maxPool2dF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, _ := attrs.(backend.PoolAttrs)
	a = a.WithDefaults()
	x, shape, err := spatialpad.MaxPoolShape(in, a)
	if err != nil {
		return nil, fmt.Errorf("metal: %w", err)
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, shape)
	if out.Numel() == 0 {
		return []*tensor.Tensor{out}, nil
	}
	h, w := x.Shape()[2], x.Shape()[3]
	if x.Numel() == 0 || max(x.Numel(), out.Numel(), a.Stride, max(h, w)+2*a.Pad) > math.MaxInt32 {
		spatialpad.MaxPoolInto(x, out, a, nil)
		return []*tensor.Tensor{out}, nil
	}
	x = x.Contiguous()
	rc := C.mtl_maxpool2d_f32(
		(*C.float)(&x.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(shape[0]*shape[1]), C.int(h), C.int(w), C.int(shape[2]), C.int(shape[3]),
		C.int(a.Kernel), C.int(a.Stride), C.int(a.Pad))
	if rc != 0 {
		return nil, fmt.Errorf("metal: maxpool2d failed (code %d)", rc)
	}
	return []*tensor.Tensor{out}, nil
}
