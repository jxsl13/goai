//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

//go:embed kernels/grid_sample.metal
var gridSampleSource string

func init() {
	if Available() {
		C.mtl_set_grid_sample_source((*C.char)(unsafe.Pointer(unsafe.StringData(gridSampleSource))), C.size_t(len(gridSampleSource)))
	}
}

// gridSampleF32 runs backend.OpGridSample on the GPU: one thread per grid
// point, bilinear with zero padding. Empty inputs take the reference path.
func gridSampleF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: grid_sample wants (x, grid), got %d inputs", len(in))
	}
	ga, ok := attrs.(backend.GridSampleAttrs)
	if !ok {
		return nil, fmt.Errorf("metal: grid_sample wants backend.GridSampleAttrs, got %T", attrs)
	}
	x, grid := in[0], in[1]
	if x.Ndim() != 4 || grid.Ndim() != 4 || grid.Shape()[3] != 2 || grid.Shape()[0] != x.Shape()[0] ||
		x.Dtype() != tensor.F32 || grid.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: grid_sample wants f32 x[N,C,H,W] and grid[N,Ho,Wo,2], got %v %v and %v %v",
			x.Dtype(), x.Shape(), grid.Dtype(), grid.Shape())
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	ho, wo := grid.Shape()[1], grid.Shape()[2]
	points := ho * wo
	if n*c*h*w == 0 || n*points == 0 || c == 0 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpGridSample, in, attrs)
	}
	if n*c*h*w > 1<<31-1 || n*c*points > 1<<31-1 {
		return nil, fmt.Errorf("metal: grid_sample tensors exceed 2^31 elements")
	}
	xc, gc := x.Contiguous(), grid.Contiguous()
	out := tensor.NewOn(ctx.Device(), tensor.F32, tensor.Shape{n, c, ho, wo})
	align := 0
	if ga.AlignCorners {
		align = 1
	}
	rc := C.mtl_grid_sample_f32(
		(*C.float)(&xc.Storage().F32()[xc.Offset()]),
		(*C.float)(&gc.Storage().F32()[gc.Offset()]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(n), C.int(c), C.int(h), C.int(w), C.int(points), C.int(align),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: grid_sample failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}
