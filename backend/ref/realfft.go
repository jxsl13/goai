package ref

import (
	"fmt"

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
		return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, false)}, nil
	}
}

func init() {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpRFFT2, dtype, realFFTKernel(false))
		std.add(backend.OpIRFFT2, dtype, realFFTKernel(true))
	}
}
