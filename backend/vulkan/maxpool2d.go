//go:build vulkan && cgo

package vulkan

// #include "vk_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

//go:embed shaders/maxpool2d.spv
var maxPool2dSpirv []byte

func maxPool2dF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, _ := attrs.(backend.PoolAttrs)
	a = a.WithDefaults()
	x, shape, err := spatialpad.MaxPoolShape(in, a)
	if err != nil {
		return nil, fmt.Errorf("vulkan: %w", err)
	}
	// MoltenVK's host round trip costs more than the CPU's four-tap
	// kernel through the measured 2 MiB input size. Respect an explicit
	// Vulkan override so callers can select the native path for any size.
	_, forced := ctx.OpBackendOverride(backend.OpMaxPool2D)
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" && !forced &&
		a.Kernel == 2 && a.Stride == 2 && a.Pad == 0 && x.Numel() <= 512*1024 {
		if cpu, ok := cpuPrefers(backend.OpMaxPool2D, tensor.F32); ok {
			return backend.Execute(ctx.WithBackend(cpu), backend.OpMaxPool2D, in, a)
		}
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
	rc := C.vk_maxpool2d_f32(
		(*C.uint32_t)(unsafe.Pointer(&maxPool2dSpirv[0])), C.int(len(maxPool2dSpirv)),
		(*C.float)(&x.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(shape[0]*shape[1]), C.int(h), C.int(w), C.int(shape[2]), C.int(shape[3]),
		C.int(a.Kernel), C.int(a.Stride), C.int(a.Pad))
	if rc == -9 {
		spatialpad.MaxPoolInto(x, out, a, nil)
		return []*tensor.Tensor{out}, nil
	}
	if rc != 0 {
		return nil, fmt.Errorf("vulkan: maxpool2d failed (code %d)", rc)
	}
	return []*tensor.Tensor{out}, nil
}
