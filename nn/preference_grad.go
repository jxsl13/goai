package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// DPOAndGrads returns the detached [DPO] loss followed by the chosen
// and rejected policy gradients in argument order. Use [DPO] to
// compose objectives on the same tape.
func DPOAndGrads(ctx *backend.Context, policyChosen, policyRejected, refChosen, refRejected *tensor.Tensor, opts ...PrefOption) (loss, chosen, rejected *tensor.Tensor, err error) {
	return preferenceGrad(ctx, backend.OpDPO, []*tensor.Tensor{policyChosen, policyRejected, refChosen, refRejected}, opts)
}

// IPOAndGrads returns the detached [IPO] loss followed by the chosen
// and rejected policy gradients in argument order. Use [IPO] to
// compose objectives on the same tape.
func IPOAndGrads(ctx *backend.Context, policyChosen, policyRejected, refChosen, refRejected *tensor.Tensor, opts ...PrefOption) (loss, chosen, rejected *tensor.Tensor, err error) {
	return preferenceGrad(ctx, backend.OpIPO, []*tensor.Tensor{policyChosen, policyRejected, refChosen, refRejected}, opts)
}

// CPOAndGrads returns the detached [CPO] loss followed by the chosen
// and rejected policy gradients in argument order. Use [CPO] to
// compose objectives on the same tape.
func CPOAndGrads(ctx *backend.Context, policyChosen, policyRejected *tensor.Tensor, opts ...PrefOption) (loss, chosen, rejected *tensor.Tensor, err error) {
	return preferenceGrad(ctx, backend.OpCPO, []*tensor.Tensor{policyChosen, policyRejected}, opts)
}

// SimPOAndGrads returns the detached [SimPO] loss followed by the chosen
// and rejected policy gradients in argument order. Use [SimPO] to
// compose objectives on the same tape.
func SimPOAndGrads(ctx *backend.Context, policyChosenAvg, policyRejectedAvg *tensor.Tensor, opts ...PrefOption) (loss, chosen, rejected *tensor.Tensor, err error) {
	return preferenceGrad(ctx, backend.OpSimPO, []*tensor.Tensor{policyChosenAvg, policyRejectedAvg}, opts)
}

// ORPOAndGrads returns the detached [ORPO] loss followed by the chosen
// and rejected policy gradients in argument order. Use [ORPO] to
// compose objectives on the same tape.
func ORPOAndGrads(ctx *backend.Context, policyChosenAvg, policyRejectedAvg *tensor.Tensor, opts ...PrefOption) (loss, chosen, rejected *tensor.Tensor, err error) {
	return preferenceGrad(ctx, backend.OpORPO, []*tensor.Tensor{policyChosenAvg, policyRejectedAvg}, opts)
}

// KTOAndGrad returns the detached [KTO] loss and its policy gradient.
// The reference and feedback labels are frozen. Pass the gradient to
// Tape.BackwardOnceGrad at policyLogps to train the upstream model.
func KTOAndGrad(ctx *backend.Context, policyLogps, refLogps, labels *tensor.Tensor, opts ...PrefOption) (loss, gradient *tensor.Tensor, err error) {
	loss, gradient, _, err = preferenceGrad(ctx, backend.OpKTO, []*tensor.Tensor{policyLogps, refLogps, labels}, opts)
	return
}

func preferenceGrad(ctx *backend.Context, op backend.Op, in []*tensor.Tensor, opts []PrefOption) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	host := true
	for _, x := range in {
		if x == nil {
			return nil, nil, nil, fmt.Errorf("nn: %v missing operand", op)
		}
		host = host && x.Device().Kind() == tensor.KindCPU
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		ctx = ctx.WithBackend(backend.Default())
	}
	op, attrs := preferenceAttrs(op, opts)
	if host && canFuseHost(ctx.WithRecorder(nil), op, in[0].Dtype()) {
		out, err := preference.LossAndGrad(op, in, attrs)
		if err != nil {
			return nil, nil, nil, err
		}
		return out[len(in)], out[0], out[1], nil
	}
	// A tape identifies values by pointer. A separate view keeps the two
	// partial derivatives distinct even for identical policy arguments.
	inputs := in[:2]
	if op == backend.OpKTO {
		inputs = in[:1]
	} else if in[0] == in[1] && in[1].Ndim() == 1 {
		v, err := in[1].Slice(0, 0, in[1].Numel())
		if err != nil {
			return nil, nil, nil, err
		}
		in[1] = v
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	out, err := backend.Execute(ctx.WithRecorder(tape), op, in, attrs)
	if err != nil {
		return nil, nil, nil, err
	}
	if err = tape.BackwardOnce(out[0], inputs); err != nil {
		return nil, nil, nil, err
	}
	return out[0], tape.Grad(in[0]), tape.Grad(in[1]), nil
}
