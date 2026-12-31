package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/routerloss"
	"github.com/jxsl13/goai/tensor"
)

// ZLossAndGrad returns [ZLoss] and its logit gradient, detached from
// the caller's tape. Use the gradient with Tape.BackwardOnceGrad.
func ZLossAndGrad(ctx *backend.Context, logits *tensor.Tensor, coeff float64) (loss, gradient *tensor.Tensor, err error) {
	return routerGrad(ctx, logits, nil, routerloss.Config{Z: true, Coeff: coeff})
}

// MoEBalanceLossAndGrad returns the detached [MoEBalanceLoss] and gate
// logit gradient. The top-one assignments are treated as constants.
func MoEBalanceLossAndGrad(ctx *backend.Context, logits, assignments *tensor.Tensor, alpha float64) (loss, gradient *tensor.Tensor, err error) {
	return routerGrad(ctx, logits, assignments, routerloss.Config{Balance: true, Alpha: alpha})
}

// MoERouterLossAndGrad returns the sum of [MoEBalanceLoss] and [ZLoss]
// and its gradient with respect to gate logits. The host implementation
// shares one softmax per token. Both outputs are detached. Add the
// gradient to other gate gradients before propagating through the router.
func MoERouterLossAndGrad(ctx *backend.Context, logits, assignments *tensor.Tensor, alpha, zCoeff float64) (loss, gradient *tensor.Tensor, err error) {
	return routerGrad(ctx, logits, assignments, routerloss.Config{Balance: true, Alpha: alpha, Z: true, Coeff: zCoeff})
}

func routerGrad(ctx *backend.Context, x, ids *tensor.Tensor, c routerloss.Config) (*tensor.Tensor, *tensor.Tensor, error) {
	if x == nil || c.Balance && ids == nil {
		return nil, nil, fmt.Errorf("nn: missing router loss input")
	}
	if c.Balance && c.Alpha <= 0 {
		c.Alpha = 0.01
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		ctx = ctx.WithBackend(backend.Default())
	}
	host := ctx.WithRecorder(nil)
	if x.Device().Kind() == tensor.KindCPU &&
		(!c.Balance || ids.Device().Kind() == tensor.KindCPU && canFuseHost(host, backend.OpMoEBalance, x.Dtype())) &&
		(!c.Z || canFuseHost(host, backend.OpZLoss, x.Dtype())) {
		c.Loss, c.Gradient, c.Seed = true, true, 1
		return c.Run(x, ids)
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	ctx = ctx.WithRecorder(tape)
	var y *tensor.Tensor
	var err error
	if c.Balance {
		y, err = MoEBalanceLoss(ctx, x, ids, c.Alpha)
		if err != nil {
			return nil, nil, err
		}
	}
	if c.Z {
		z, e := ZLoss(ctx, x, c.Coeff)
		if e != nil {
			return nil, nil, e
		}
		if y == nil {
			y = z
		} else {
			y, err = exec1(ctx, backend.OpAdd, nil, y, z)
			if err != nil {
				return nil, nil, err
			}
		}
	}
	if err = tape.BackwardOnce(y, []*tensor.Tensor{x}); err != nil {
		return nil, nil, err
	}
	return y, tape.Grad(x), nil
}
