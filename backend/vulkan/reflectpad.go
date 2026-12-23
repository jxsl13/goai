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

//go:embed shaders/reflect_pad2d.spv
var reflectPadSpirv []byte

func reflectPad2dF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	pad, ok := attrs.(backend.ReflectPad2DAttrs)
	if !ok && attrs != nil {
		return nil, fmt.Errorf("reflect_pad2d wants backend.ReflectPad2DAttrs, got %T", attrs)
	}
	x, shape, err := spatialpad.ReflectInput(in, pad)
	if err != nil {
		return nil, err
	}
	count := shape.Numel()
	if x.Dtype() != tensor.F32 || count > math.MaxInt32 {
		return nil, fmt.Errorf("vulkan: reflect_pad2d requires f32 and at most %d output elements", math.MaxInt32)
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, shape)
	if count == 0 {
		return []*tensor.Tensor{out}, nil
	}
	x = x.Contiguous()
	rc := C.vk_reflect_pad2d_f32(
		(*C.uint32_t)(unsafe.Pointer(&reflectPadSpirv[0])), C.int(len(reflectPadSpirv)),
		(*C.float)(&x.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(shape[0]*shape[1]), C.int(x.Shape()[2]), C.int(x.Shape()[3]),
		C.int(shape[2]), C.int(shape[3]), C.int(pad.Top), C.int(pad.Left))
	if rc != 0 {
		return nil, fmt.Errorf("vulkan: reflect_pad2d failed (code %d)", rc)
	}
	return []*tensor.Tensor{out}, nil
}
