package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/realfft"
	"github.com/jxsl13/goai/tensor"
)

func fftGeometry(in []*tensor.Tensor, attrs backend.Attrs, inverse bool) (realfft.Geometry, error) {
	a, ok := attrs.(backend.FFT2Attrs)
	if !ok && attrs != nil {
		return realfft.Geometry{}, fmt.Errorf("real FFT wants backend.FFT2Attrs, got %T", attrs)
	}
	return realfft.Validate(in, a, inverse)
}

func realFFTKernel(inverse bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		g, err := fftGeometry(in, attrs, inverse)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{realfft.Transform(ctx.Device(), g, true)}, nil
	}
}

var forwardFFTInto = realFFTIntoKernel(false)
var inverseFFTInto = realFFTIntoKernel(true)

func realFFTIntoKernel(inverse bool) backend.IntoKernel {
	return func(_ *backend.Context, in, out []*tensor.Tensor, attrs backend.Attrs) error {
		g, err := fftGeometry(in, attrs, inverse)
		if err != nil {
			return err
		}
		if len(out) != 1 || out[0] == nil {
			return fmt.Errorf("cpu: real FFT requires one destination")
		}
		dst := out[0]
		if dst.Dtype() != g.Input.Dtype() || !dst.Shape().Equal(g.Output) || !dst.IsContiguous() || dst.Offset() != 0 || dst.Device().Kind() != tensor.KindCPU {
			return fmt.Errorf("cpu: real FFT needs contiguous offset-zero CPU output %v/%v", g.Output, g.Input.Dtype())
		}
		realfft.TransformInto(dst, g, true)
		return nil
	}
}

func init() {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpRFFT2, dtype, realFFTKernel(false))
		std.add(backend.OpIRFFT2, dtype, realFFTKernel(true))
	}
}
