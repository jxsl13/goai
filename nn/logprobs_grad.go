package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type tokenGradBackend interface {
	TokenLogProbsAndGrad(*tensor.Tensor, []int, *tensor.Tensor, func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, *tensor.Tensor, error)
}

// TokenLogProbsAndGrad returns [TokenLogProbs] and the logit gradient of
// their dot product with cotangent. The weights must have shape [seq]
// and the logits' dtype. Both results are detached from the caller's tape.
func TokenLogProbsAndGrad(ctx *backend.Context, logits *tensor.Tensor, targets []int, cotangent *tensor.Tensor) (scores, gradient *tensor.Tensor, err error) {
	if cotangent == nil {
		return nil, nil, fmt.Errorf("nn: missing token cotangent")
	}
	return tokenGrad(ctx, logits, targets, cotangent, nil)
}

// TokenLossAndGrad computes a scalar objective on [TokenLogProbs] and
// returns the loss and its gradient with respect to logits. The objective
// runs once with a private tape. Build it using the provided context and
// treat the scores as read-only. Only paths through the scores contribute
// to the result. Both results are detached from the caller's tape.
// Use the gradient with Tape.BackwardOnceGrad to train the upstream model.
func TokenLossAndGrad(ctx *backend.Context, logits *tensor.Tensor, targets []int, objective func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error)) (loss, gradient *tensor.Tensor, err error) {
	if objective == nil {
		return nil, nil, fmt.Errorf("nn: missing token objective")
	}
	ctx = tokenContext(ctx)
	derive := func(scores *tensor.Tensor) (*tensor.Tensor, error) {
		tape := autograd.NewTapeOn(ctx.Backend)
		y, e := objective(ctx.WithRecorder(tape), scores)
		if e != nil {
			return nil, e
		}
		if y == nil || y.Ndim() != 0 {
			return nil, fmt.Errorf("nn: token objective must return a scalar")
		}
		if e = tape.BackwardOnce(y, []*tensor.Tensor{scores}); e != nil {
			return nil, e
		}
		g := tape.Grad(scores)
		if g == nil {
			return nil, fmt.Errorf("nn: token objective disconnected from scores")
		}
		loss = y
		return g, nil
	}
	_, gradient, err = tokenGrad(ctx, logits, targets, nil, derive)
	if err != nil {
		return nil, nil, err
	}
	return loss, gradient, nil
}

func tokenContext(ctx *backend.Context) *backend.Context {
	if ctx == nil {
		return backend.NewContext()
	}
	if ctx.Backend == nil {
		return ctx.WithBackend(backend.Default())
	}
	return ctx
}

func tokenGrad(ctx *backend.Context, logits *tensor.Tensor, targets []int, cot *tensor.Tensor, derive func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, *tensor.Tensor, error) {
	if logits == nil {
		return nil, nil, fmt.Errorf("nn: missing logits")
	}
	ctx = tokenContext(ctx)
	if canFuseHost(ctx.WithRecorder(nil), backend.OpTokenLogProbs, logits.Dtype()) {
		cpu, _ := backend.Get(backend.CPU)
		if provider, ok := cpu.(tokenGradBackend); ok {
			if scores, dx, err := provider.TokenLogProbsAndGrad(logits, targets, cot, derive); scores != nil || err != nil {
				return scores, dx, err
			}
		}
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	scores, err := TokenLogProbs(ctx.WithRecorder(tape), logits, targets)
	if err != nil {
		return nil, nil, err
	}
	if derive != nil {
		cot, err = derive(scores)
		if err != nil {
			return nil, nil, err
		}
	}
	if err = tape.BackwardOnceGrad(scores, cot, []*tensor.Tensor{logits}); err != nil {
		return nil, nil, err
	}
	return scores, tape.Grad(logits), nil
}
