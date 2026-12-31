package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	for _, op := range []backend.Op{backend.OpKTO, backend.OpDPO, backend.OpIPO, backend.OpSimPO, backend.OpCPO, backend.OpORPO} {
		kernel := func(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
			return preference.Run(op, in, attrs, nil)
		}
		std.add(op, tensor.F32, kernel)
		std.add(op, tensor.F64, kernel)
	}
}
