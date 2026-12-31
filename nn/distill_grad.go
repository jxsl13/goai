package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type distillGradientBackend interface {
	DistillLossAndGrad(student, teacher *tensor.Tensor, temperature float64) (loss, gradient *tensor.Tensor)
}

// DistillLossAndGrad returns [DistillLoss] and its derivative with respect
// to the student logits for a frozen teacher. Both results are detached.
// Supply the gradient to Tape.BackwardOnceGrad with the student logits as
// the output to train the upstream model. Use DistillLoss instead when
// combining losses on the same tape.
//
// Matching CPU logits can share the two softmax rows between loss and
// gradient. Other configurations use a private tape. Neither path records
// on ctx's recorder or modifies the logits.
func DistillLossAndGrad(ctx *backend.Context, student, teacher *tensor.Tensor, temperature float64) (loss, gradient *tensor.Tensor, err error) {
	if student == nil || teacher == nil {
		return nil, nil, fmt.Errorf("nn: distillation requires student and teacher logits")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		ctx = ctx.WithBackend(backend.Default())
	}
	if temperature <= 0 {
		temperature = 1
	}
	if !ctx.HasOpBackendOverrides() {
		cpu, ok := backend.Get(backend.CPU)
		blas, hasBLAS := backend.Get(backend.BLAS)
		if ok && (ctx.Backend == cpu || hasBLAS && ctx.Backend == blas) {
			if fused, ok := cpu.(distillGradientBackend); ok {
				if l, g := fused.DistillLossAndGrad(student, teacher, temperature); l != nil {
					return l, g, nil
				}
			}
		}
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	loss, err = DistillLoss(ctx.WithRecorder(tape), student, teacher, temperature)
	if err != nil {
		return nil, nil, err
	}
	if err = tape.BackwardOnce(loss, []*tensor.Tensor{student}); err != nil {
		return nil, nil, err
	}
	return loss, tape.Grad(student), nil
}
