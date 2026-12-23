package transposeconv

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Geometry holds the dimensions of a validated transposed convolution.
type Geometry struct {
	Input, Weights, Bias *tensor.Tensor
	Attrs                backend.ConvTranspose2DAttrs
	Output               tensor.Shape
}

// Validate checks geometry before any packing or output allocation.
func Validate(in []*tensor.Tensor, a backend.ConvTranspose2DAttrs) (Geometry, error) {
	if len(in) < 2 || len(in) > 3 || in[0] == nil || in[1] == nil {
		return Geometry{}, fmt.Errorf("conv_transpose2d wants (input, weights[, bias])")
	}
	x, w := in[0], in[1]
	if x.Ndim() != 4 || w.Ndim() != 4 || x.Shape()[1] != w.Shape()[0] ||
		x.Shape()[1] == 0 || w.Shape()[1] == 0 {
		return Geometry{}, fmt.Errorf("conv_transpose2d needs compatible NCHW input and [Cin,Cout/groups,KH,KW] weights, got %v and %v", x.Shape(), w.Shape())
	}
	if dt := x.Dtype(); (dt != tensor.F32 && dt != tensor.F64) || dt != w.Dtype() {
		return Geometry{}, fmt.Errorf("conv_transpose2d needs matching f32 or f64 input and weights")
	}
	for _, v := range []*int{&a.StrideH, &a.StrideW, &a.DilationH, &a.DilationW, &a.Groups} {
		if *v == 0 {
			*v = 1
		}
	}
	cg := w.Shape()[1]
	if a.Groups < 1 || x.Shape()[1]%a.Groups != 0 || cg > math.MaxInt/a.Groups {
		return Geometry{}, fmt.Errorf("conv_transpose2d invalid groups %d for %d input channels and %d output channels per group", a.Groups, x.Shape()[1], cg)
	}
	c := cg * a.Groups
	oh, validH := outputAxis(x.Shape()[2], w.Shape()[2], a.StrideH, a.PadH, a.DilationH, a.OutputPadH)
	ow, validW := outputAxis(x.Shape()[3], w.Shape()[3], a.StrideW, a.PadW, a.DilationW, a.OutputPadW)
	if !validH || !validW {
		return Geometry{}, fmt.Errorf("conv_transpose2d invalid spatial geometry for %v, %v and %+v", x.Shape(), w.Shape(), a)
	}
	out := tensor.Shape{x.Shape()[0], c, oh, ow}
	bytes := x.Dtype().Size()
	for i := len(out) - 1; i >= 0; i-- {
		if out[i] != 0 && bytes > math.MaxInt/out[i] {
			return Geometry{}, fmt.Errorf("conv_transpose2d output %v exceeds addressable size", out)
		}
		bytes *= out[i]
	}
	var bias *tensor.Tensor
	if len(in) == 3 {
		bias = in[2]
		if bias == nil || bias.Ndim() != 1 || bias.Shape()[0] != c || bias.Dtype() != x.Dtype() {
			return Geometry{}, fmt.Errorf("conv_transpose2d bias needs %d %v elements", c, x.Dtype())
		}
	}
	return Geometry{x, w, bias, a, out}, nil
}

func outputAxis(size, kernel, stride, pad, dilation, extra int) (int, bool) {
	if size < 1 || kernel < 1 || stride < 1 || dilation < 1 || pad < 0 ||
		extra < 0 || (extra >= stride && extra >= dilation) ||
		kernel-1 > math.MaxInt/dilation {
		return 0, false
	}
	span := (kernel - 1) * dilation
	if extra >= math.MaxInt-span || size-1 > (math.MaxInt-span-extra-1)/stride {
		return 0, false
	}
	extent := (size-1)*stride + span + extra + 1
	if pad > (extent-1)/2 {
		return 0, false
	}
	return extent - 2*pad, true
}
