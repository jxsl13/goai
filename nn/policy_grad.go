package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

// GRPOLossAndGrad returns the detached [GRPOLoss] and its derivative
// with respect to logpNew. Use the derivative as the cotangent for
// Tape.BackwardOnceGrad on logpNew. Use GRPOLoss instead to compose
// several objectives on one tape.
func GRPOLossAndGrad(ctx *backend.Context, logpNew, logpOld, logpRef, advantage *tensor.Tensor, opts ...GRPOOption) (loss, gradient *tensor.Tensor, err error) {
	cfg := grpoOptions(opts)
	if logpRef == nil || logpNew == nil || !logpRef.Shape().Equal(logpNew.Shape()) {
		return nil, nil, fmt.Errorf("nn: GRPO reference must match policy shape")
	}
	return policyLossAndGrad(ctx, logpNew, logpOld, logpRef, advantage, cfg)
}

// PPOClipLossAndGrad returns the detached [PPOClipLoss] and its gradient
// with respect to logpNew. Neither result records on the caller's tape.
func PPOClipLossAndGrad(ctx *backend.Context, logpNew, logpOld, advantage *tensor.Tensor, epsilon float64) (loss, gradient *tensor.Tensor, err error) {
	if epsilon <= 0 {
		epsilon = 0.2
	}
	return policyLossAndGrad(ctx, logpNew, logpOld, nil, advantage, grpoConfig{epsilon: epsilon})
}

func policyLossAndGrad(ctx *backend.Context, x, old, ref, adv *tensor.Tensor, cfg grpoConfig) (*tensor.Tensor, *tensor.Tensor, error) {
	if x == nil || old == nil || adv == nil {
		return nil, nil, fmt.Errorf("nn: missing policy loss input")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		ctx = ctx.WithBackend(backend.Default())
	}
	op := backend.OpPPOClip
	in := []*tensor.Tensor{x, old, adv}
	if cfg.beta != 0 {
		op = backend.OpGRPO
		in = []*tensor.Tensor{x, old, ref, adv}
	}
	detached := ctx.WithRecorder(nil)
	if canFuseHost(detached, op, x.Dtype()) {
		eps := backend.PPOClipAttrs{Epsilon: cfg.epsilon}.WithDefaults().Epsilon
		if loss, grad := policyclip.LossAndGrad(in, eps, cfg.beta); loss != nil {
			return loss, grad, nil
		}
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	var loss *tensor.Tensor
	var err error
	if ref == nil {
		loss, err = PPOClipLoss(ctx.WithRecorder(tape), x, old, adv, cfg.epsilon)
	} else {
		loss, err = grpoLoss(ctx.WithRecorder(tape), x, old, ref, adv, cfg)
	}
	if err != nil {
		return nil, nil, err
	}
	if err = tape.BackwardOnce(loss, []*tensor.Tensor{x}); err != nil {
		return nil, nil, err
	}
	return loss, tape.Grad(x), nil
}
