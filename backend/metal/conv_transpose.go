//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"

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
	if out := convTransposeStride2Graph(ctx, g); out != nil {
		return []*tensor.Tensor{out}, nil
	}
	out, err := transposeconv.Lowered(ctx, g)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

// convTransposeStride2Graph uses the native convolution input-gradient for the
// stride-two upsampling stage used by the LaMa generator.
func convTransposeStride2Graph(ctx *backend.Context, g transposeconv.Geometry) *tensor.Tensor {
	a := g.Attrs
	w := g.Weights.Shape()
	if g.Input.Dtype() != tensor.F32 || a.Groups != 1 || a.StrideH != 2 || a.StrideW != 2 || a.PadH != 1 || a.PadW != 1 ||
		a.OutputPadH != 1 || a.OutputPadW != 1 || a.DilationH != 1 || a.DilationW != 1 ||
		w[2] != 3 || w[3] != 3 || g.Output.Numel() == 0 ||
		max(g.Input.Numel(), g.Weights.Numel(), g.Output.Numel()) > math.MaxInt32 {
		return nil
	}
	xc, wc := g.Input.Contiguous(), g.Weights.Contiguous()
	x, filter := xc.Storage().F32(), wc.Storage().F32()
	var bias *C.float
	if g.Bias != nil {
		bias = (*C.float)(&g.Bias.Contiguous().Storage().F32()[0])
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, g.Output)
	rc := C.mtl_conv_transpose_stride2_f32((*C.float)(&x[0]), (*C.float)(&filter[0]), bias,
		(*C.float)(&out.Storage().F32()[0]), C.int(g.Output[0]), C.int(g.Input.Shape()[1]),
		C.int(g.Input.Shape()[2]), C.int(g.Input.Shape()[3]), C.int(g.Output[1]))
	if rc != 0 {
		return nil
	}
	return out
}
