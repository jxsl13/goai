//go:build vulkan && cgo

package vulkan

// #include "vk_bridge.h"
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

//go:embed shaders/resize2d.spv
var resize2dSpirv []byte

func resize2dF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, ok := attrs.(backend.UpsampleAttrs)
	if !ok || len(in) != 1 {
		return nil, fmt.Errorf("vulkan: upsample2d wants one input and backend.UpsampleAttrs")
	}
	x := in[0]
	shape, err := spatialpad.UpsampleShape(x, a)
	if err != nil {
		return nil, err
	}
	if x.Dtype() != tensor.F32 || max(x.Numel(), shape.Numel()) > math.MaxInt32 {
		return nil, fmt.Errorf("vulkan: upsample2d requires f32 and at most %d elements", math.MaxInt32)
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, shape)
	if out.Numel() == 0 {
		return []*tensor.Tensor{out}, nil
	}
	h, w := x.Shape()[2], x.Shape()[3]
	plan, err := spatialpad.PlanResize(h, w, a)
	if err != nil {
		return nil, err
	}
	x = x.Contiguous()
	rc := C.vk_resize2d_f32(
		(*C.uint32_t)(unsafe.Pointer(&resize2dSpirv[0])), C.int(len(resize2dSpirv)),
		(*C.float)(&x.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		(*C.uint32_t)(&plan.Rows[0]), (*C.uint32_t)(&plan.Cols[0]),
		C.int(shape[0]*shape[1]), C.int(h), C.int(w), C.int(a.OutH), C.int(a.OutW),
		C.int(plan.Mode))
	if rc == -9 {
		fallback, err := spatialpad.Upsample(x, a, nil)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{fallback}, nil
	}
	if rc != 0 {
		return nil, fmt.Errorf("vulkan: upsample2d failed (code %d)", rc)
	}
	return []*tensor.Tensor{out}, nil
}
