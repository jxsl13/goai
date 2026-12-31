package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/tensor"
)

func routedCombineKernel(_ *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	return hostmoe.Combine(in)
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpRoutedCombine, dt, routedCombineKernel)
	}
}
