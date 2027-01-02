package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func siluInto(ctx *backend.Context, in, out []*tensor.Tensor, _ backend.Attrs) error {
	if len(in) != 1 {
		return fmt.Errorf("cpu: SiLU expects one input")
	}
	return siluDestination(ctx, in, out, false)
}

func siluGradInto(ctx *backend.Context, in, out []*tensor.Tensor, _ backend.Attrs) error {
	if len(in) != 2 || !in[0].Shape().Equal(in[1].Shape()) {
		return fmt.Errorf("cpu: SiLU backward expects matching input and gradient shapes")
	}
	return siluDestination(ctx, in, out, true)
}

func siluDestination(ctx *backend.Context, in, outputs []*tensor.Tensor, backward bool) error {
	if len(outputs) != 1 || outputs[0] == nil {
		return fmt.Errorf("cpu: SiLU needs one destination")
	}
	x, dst := in[0], outputs[0]
	if x.Dtype() != dst.Dtype() || !dst.Shape().Equal(x.Shape()) || !dst.IsContiguous() || dst.Offset() != 0 || dst.Device().Kind() != ctx.Device().Kind() {
		return fmt.Errorf("cpu: invalid SiLU destination")
	}
	// The FP64 derivative stores sigmoid values in dst before reading
	// the inputs again. Preserve overlapping views and wrapped slices.
	safe := func(v *tensor.Tensor) *tensor.Tensor {
		if dst.Storage() == v.Storage() || dst.Dtype() == tensor.F32 && strided.OverlapF32(dst.Storage().F32(), v.Storage().F32()) {
			return v.Cast(v.Dtype())
		}
		return v
	}
	if !backward {
		return siluTo(dst, safe(x))
	}
	if in[1].Dtype() != x.Dtype() {
		// Retain mixed-gradient semantics of the allocating kernel.
		val, err := backend.Execute(ctx, backend.OpSiLUBackward, in, nil)
		if err != nil {
			return err
		}
		if x.Dtype() == tensor.F32 {
			copy(dst.Storage().F32(), val[0].Storage().F32())
		} else {
			copy(dst.Storage().F64(), val[0].Storage().F64())
		}
		return nil
	}
	if x.Dtype() == tensor.F32 {
		siluGradToF32(dst, safe(x), safe(in[1]))
	} else {
		siluGradToF64(dst, safe(x), safe(in[1]))
	}
	return nil
}
