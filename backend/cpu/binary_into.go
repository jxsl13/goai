package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func mulIntoKernel(ctx *backend.Context, in, out []*tensor.Tensor, _ backend.Attrs) error {
	return binaryInto(ctx, backend.OpMul, in, out)
}

func addIntoKernel(ctx *backend.Context, in, out []*tensor.Tensor, _ backend.Attrs) error {
	return binaryInto(ctx, backend.OpAdd, in, out)
}

func binaryInto(ctx *backend.Context, op backend.Op, in, outputs []*tensor.Tensor) error {
	if len(in) != 2 {
		return fmt.Errorf("cpu: binary op wants 2 inputs, got %d", len(in))
	}
	a, b := in[0], in[1]
	if a.Dtype() != b.Dtype() {
		return fmt.Errorf("cpu: binary dtype mismatch %v vs %v", a.Dtype(), b.Dtype())
	}
	if len(outputs) != 1 || outputs[0] == nil {
		return fmt.Errorf("cpu: %v into requires one output", op)
	}
	out := outputs[0]
	shape, err := binaryShape(a, b)
	if err != nil {
		return err
	}
	if !out.Shape().Equal(shape) || out.Dtype() != a.Dtype() || !out.IsContiguous() || out.Offset() != 0 || out.Device().Kind() != ctx.Device().Kind() {
		return fmt.Errorf("cpu: %v into needs a dense output matching the broadcast shape and input dtype", op)
	}
	a, b = binarySource(out, a), binarySource(out, b)
	if out.Dtype().IsFloat16() {
		halfBinary{out.Dtype(), op == backend.OpMul}.write(out, a, b)
		return nil
	}
	if op == backend.OpMul {
		return binaryTo(out, a, b, op, mulF64, mulF32)
	}
	return binaryTo(out, a, b, op, addF64, addF32)
}

// Snapshot any overlap that could overwrite an unread value, including
// separately wrapped FP32 slices. A matching full-width FP32/64 operand
// can be updated in place. Half kernels may replay NaNs from their inputs.
func binarySource(out, x *tensor.Tensor) *tensor.Tensor {
	if out.Numel() == 0 {
		return x
	}
	same := x.Storage() == out.Storage()
	exact := same && x.Offset() == 0
	if !same && x.Dtype() == tensor.F32 {
		src, dst := x.Storage().F32(), out.Storage().F32()[:out.Numel()]
		same = strided.OverlapF32(src, dst)
		exact = same && x.Offset() == 0 && &src[0] == &dst[0]
	}
	if !same || exact && !x.Dtype().IsFloat16() && x.IsContiguous() && x.Shape().Equal(out.Shape()) {
		return x
	}
	if !x.IsContiguous() || x.Offset() != 0 {
		return x.Contiguous()
	}
	return x.Cast(x.Dtype())
}
