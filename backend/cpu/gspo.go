package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

func gspoKernel(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	a, _ := attrs.(backend.GSPOAttrs)
	y, _, err := policyclip.Sequence(in, a.Lengths, a.WithDefaults().Epsilon, 0, true, false)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{y}, nil
}

func init() {
	std.add(backend.OpGSPO, tensor.F32, gspoKernel)
	std.add(backend.OpGSPO, tensor.F64, gspoKernel)
}
