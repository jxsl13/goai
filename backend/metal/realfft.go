//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/realfft"
	"github.com/jxsl13/goai/tensor"
)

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
		if max(g.Input.Numel(), g.Output.Numel()) > math.MaxInt32 {
			return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
		}
		out := tensor.NewOn(ctx.Device(), tensor.F32, g.Output)
		if g.Planes == 0 {
			return []*tensor.Tensor{out}, nil
		}
		src := g.Input.Contiguous()
		rc := C.mtl_real_fft2_f32((*C.float)(&src.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
			C.int(g.Planes), C.int(g.Height), C.int(g.Width), C.int(g.Norm), boolToCInt(inverse))
		if rc == -9 {
			return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
		}
		if rc != 0 {
			return nil, fmt.Errorf("metal: real FFT failed (code %d)", rc)
		}
		return []*tensor.Tensor{out}, nil
	}
}
