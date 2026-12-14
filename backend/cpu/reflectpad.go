package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

func reflectPad2dKernel(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	pad, ok := attrs.(backend.ReflectPad2DAttrs)
	if !ok && attrs != nil {
		return nil, fmt.Errorf("reflect_pad2d wants backend.ReflectPad2DAttrs, got %T", attrs)
	}
	out, err := spatialpad.ReflectPad(in, pad, parallelWork)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpReflectPad2D, dt, reflectPad2dKernel)
	}
}
