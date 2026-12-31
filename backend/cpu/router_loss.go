package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/routerloss"
	"github.com/jxsl13/goai/tensor"
)

func routerLossKernel(balance bool) backend.Kernel {
	return func(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		c := routerloss.Config{Balance: balance, Z: !balance, Loss: true}
		var ids *tensor.Tensor
		if balance {
			if len(in) != 2 {
				return nil, fmt.Errorf("cpu: balance loss requires logits and assignments")
			}
			ids = in[1]
			a, _ := attrs.(backend.MoEBalanceAttrs)
			c.Alpha = a.WithDefaults().Alpha
		} else {
			if len(in) != 1 {
				return nil, fmt.Errorf("cpu: z-loss requires logits")
			}
			a, _ := attrs.(backend.ZLossAttrs)
			c.Coeff = a.Coeff
		}
		loss, _, err := c.Run(in[0], ids)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{loss}, nil
	}
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpMoEBalance, dt, routerLossKernel(true))
		std.add(backend.OpZLoss, dt, routerLossKernel(false))
	}
}
