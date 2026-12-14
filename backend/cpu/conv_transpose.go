package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/transposeconv"
	"github.com/jxsl13/goai/tensor"
)

func convTranspose2dKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, ok := attrs.(backend.ConvTranspose2DAttrs)
	if !ok && attrs != nil {
		return nil, fmt.Errorf("conv_transpose2d wants backend.ConvTranspose2DAttrs, got %T", attrs)
	}
	g, err := transposeconv.Validate(in, a)
	if err != nil {
		return nil, err
	}
	out, err := transposeconv.Lowered(ctx, g)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpConvTranspose2D, dtype, convTranspose2dKernel)
	}
}
