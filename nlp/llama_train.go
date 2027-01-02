package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// LossAndGrad runs Llama with a private tape and returns cross-entropy and
// gradients in [Llama.Params] order. Supply one aligned class index per
// token. Use [nn.WithIgnoreIndex] for prompt or padding positions. For
// per-token loss the gradient is seeded with ones, as in [autograd.Tape.BackwardOnce].
// The caller's recorder does not receive this private graph.
func (m *Llama) LossAndGrad(ctx *backend.Context, tokens []int, targets *tensor.Tensor, opts ...nn.CEOption) (*tensor.Tensor, []*tensor.Tensor, error) {
	if m == nil || targets == nil || targets.Ndim() != 1 || targets.Numel() != len(tokens) {
		return nil, nil, fmt.Errorf("nlp: Llama.LossAndGrad needs a model and one target per token")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, nil, fmt.Errorf("nlp: Llama.LossAndGrad requires a backend")
	}
	var a backend.CrossEntropyAttrs
	for _, opt := range opts {
		opt(&a)
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	recording := ctx.WithRecorder(tape)
	h, err := m.ForwardHidden(recording, tokens)
	if err != nil {
		return nil, nil, err
	}
	return m.finishLlamaLoss(ctx, tape, h, targets, m.Params(), a)
}

func (m *Llama) finishLlamaLoss(ctx *backend.Context, tape *autograd.Tape, h, targets *tensor.Tensor, params []*tensor.Tensor, a backend.CrossEntropyAttrs) (*tensor.Tensor, []*tensor.Tensor, error) {
	recording := ctx.WithRecorder(tape)
	var err error
	private := ctx.Recorder == nil && len(m.LayerBackends) == 0 && !ctx.HasOpBackendOverrides()
	plain := m.Config.LogitsScale == 0 || m.Config.LogitsScale == 1
	var loss, seed *tensor.Tensor
	if private && plain && a.HasIgnoreIndex && a.Reduction != backend.ReductionNone {
		// Preserve all prompt tokens through causal attention. Only compact
		// the rows at the final, independent vocabulary projection.
		loss, err = nn.LinearCrossEntropy(recording, h, m.Out, targets, func(dst *backend.CrossEntropyAttrs) { *dst = a })
	} else {
		logits, e := project(recording, h, m.Out)
		if e != nil {
			return nil, nil, e
		}
		logits, e = divLogits(recording, logits, m.Config.LogitsScale)
		if e != nil {
			return nil, nil, e
		}
		if private && plain && a == (backend.CrossEntropyAttrs{}) {
			if fused, ok := ctx.Backend.(interface {
				GPTCrossEntropyGradIntoLogits(*backend.Context, *tensor.Tensor, *tensor.Tensor) *tensor.Tensor
			}); ok {
				// MatMul backward reads only the inputs. Its private output can
				// hold the upstream gradient without retaining a second matrix.
				loss = fused.GPTCrossEntropyGradIntoLogits(ctx, logits, targets)
				if loss != nil {
					seed = logits
				}
			}
		}
		if loss == nil {
			loss, err = exec1(recording, backend.OpCrossEntropy, a, logits, targets)
		}
	}
	if err != nil {
		return nil, nil, err
	}
	if seed != nil {
		err = tape.BackwardOnceGrad(seed, seed, params)
	} else {
		err = tape.BackwardOnce(loss, params)
	}
	if err != nil {
		return nil, nil, err
	}
	grads := make([]*tensor.Tensor, len(params))
	for i, p := range params {
		grads[i] = tape.Grad(p)
		if grads[i] == nil {
			return nil, nil, fmt.Errorf("nlp: Llama parameter %d has no gradient", i)
		}
	}
	return loss, grads, nil
}
