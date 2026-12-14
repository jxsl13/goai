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
	"github.com/jxsl13/goai/internal/realfft"
	"github.com/jxsl13/goai/tensor"
)

//go:embed shaders/real_fft2.spv
var realFFTSpirv []byte

//go:embed shaders/real_fft2_short.spv
var realFFTShortSpirv []byte

// Match the shared complex storage declared by the Vulkan shader.
const realFFTWorkLimit = 2048

func realFFTKernel(inverse bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		a, ok := attrs.(backend.FFT2Attrs)
		if !ok && attrs != nil {
			return nil, fmt.Errorf("real FFT wants backend.FFT2Attrs, got %T", attrs)
		}
		g, err := realfft.Validate(in, a, inverse)
		if err != nil {
			return nil, err
		}
		if g.Input.Dtype() != tensor.F32 {
			return nil, fmt.Errorf("real FFT GPU kernel wants f32 input, got %v", g.Input.Dtype())
		}
		if g.Planes == 0 {
			return []*tensor.Tensor{tensor.NewOn(ctx.Device(), tensor.F32, g.Output)}, nil
		}
		if max(g.Width, g.Height) > realFFTWorkLimit ||
			max(g.Input.Numel(), g.Output.Numel()) > math.MaxInt32 {
			return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
		}
		row, col := realfft.AxisPlan(g.Width), realfft.AxisPlan(g.Height)
		if max(row.WorkSize(), col.WorkSize()) > realFFTWorkLimit {
			return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
		}
		out := tensor.NewOn(ctx.Device(), tensor.F32, g.Output)
		x := g.Input.Contiguous()
		rp, cp := row.GPUData(), col.GPUData()
		spv, capacity := realFFTSpirv, realFFTWorkLimit
		if max(row.WorkSize(), col.WorkSize()) <= 256 {
			spv, capacity = realFFTShortSpirv, 256
		}
		rc := C.vk_real_fft2_f32(
			(*C.uint32_t)(unsafe.Pointer(&spv[0])), C.int(len(spv)), C.int(capacity),
			(*C.float)(&x.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
			(*C.float)(&rp[0]), C.int(len(rp)), C.int(row.WorkSize()),
			(*C.float)(&cp[0]), C.int(len(cp)), C.int(col.WorkSize()),
			C.int(g.Planes), C.int(g.Height), C.int(g.Width), boolToCInt(inverse), C.float(g.Scale()))
		if rc == -9 {
			return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
		}
		if rc != 0 {
			return nil, fmt.Errorf("vulkan: real FFT failed (code %d)", rc)
		}
		return []*tensor.Tensor{out}, nil
	}
}
