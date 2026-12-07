package autograd

import (
	"fmt"

	"github.com/jxsl13/goai/tensor"
)

// BackwardOnce computes the gradients of out and retains only those requested
// in inputs. It seeds the cotangent with ones, as [Tape.Backward] does.
// Once the reverse walk starts it consumes the recorded graph, even on error.
// A successful walk exposes the requested gradients through [Tape.Grad].
func (t *Tape) BackwardOnce(out *tensor.Tensor, inputs []*tensor.Tensor) error {
	if out == nil {
		return fmt.Errorf("autograd: BackwardOnce: nil output")
	}
	return t.backwardOnceGrad(out, nil, inputs)
}

// BackwardOnceGrad consumes the graph like [Tape.BackwardOnce], seeding the
// output with a caller-provided cotangent of the same shape and dtype.
// The cotangent is referenced directly and is retained if out is requested.
func (t *Tape) BackwardOnceGrad(out, cotangent *tensor.Tensor, inputs []*tensor.Tensor) error {
	if out == nil || cotangent == nil {
		return fmt.Errorf("autograd: BackwardOnceGrad: nil output or cotangent")
	}
	if cotangent.Dtype() != out.Dtype() || !cotangent.Shape().Equal(out.Shape()) {
		return fmt.Errorf("autograd: BackwardOnceGrad: cotangent %v %v must match output %v %v",
			cotangent.Dtype(), cotangent.Shape(), out.Dtype(), out.Shape())
	}
	return t.backwardOnceGrad(out, cotangent, inputs)
}

func (t *Tape) backwardOnceGrad(out, cotangent *tensor.Tensor, inputs []*tensor.Tensor) error {
	if t.anomalyErr != nil {
		return t.anomalyErr
	}
	defer func() { t.nodes = nil }()
	const retain = -1
	firstUse := make(map[*tensor.Tensor]int, len(t.nodes)+len(inputs))
	for _, input := range inputs {
		firstUse[input] = retain
	}
	if cotangent == nil {
		cotangent = scaledLike(out, 1)
	}
	t.grads = map[*tensor.Tensor]*tensor.Tensor{out: cotangent}
	var err error
	if t.hooks != nil {
		// Hooks may inspect other gradients mid-walk. Prune them only
		// once the hooks have run.
		err = t.runBackward()
	} else {
		for i, n := range t.nodes {
			recordGradientFirstUse(firstUse, n.inputs, i+1)
			recordGradientFirstUse(firstUse, n.outputs, i+1)
		}
		err = t.walkBackward(firstUse)
	}
	if err != nil {
		t.grads = nil
		return err
	}
	for x := range t.grads {
		if firstUse[x] != retain {
			delete(t.grads, x)
		}
	}
	return nil
}

// Store one-based indices so zero remains the absent-entry sentinel.
func recordGradientFirstUse(firstUse map[*tensor.Tensor]int, values []*tensor.Tensor, index int) {
	for _, x := range values {
		if firstUse[x] == 0 {
			firstUse[x] = index
		}
	}
}

func (t *Tape) dropConsumedGradients(firstUse map[*tensor.Tensor]int, values []*tensor.Tensor, index int) {
	for _, x := range values {
		if firstUse[x] == index {
			delete(firstUse, x)
			delete(t.grads, x)
		}
	}
}
