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
	firstUse := make(gradientUses, len(t.nodes)+len(inputs))
	for _, input := range inputs {
		firstUse[input] = gradientUse{first: retain, needed: true}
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
			firstUse.record(n, i+1)
		}
		err = t.walkBackward(firstUse)
	}
	if err != nil {
		t.grads = nil
		return err
	}
	for x := range t.grads {
		if firstUse[x].first != retain {
			delete(t.grads, x)
		}
	}
	return nil
}

type gradientUse struct {
	first  int  // one-based first appearance, -1 for a requested gradient
	needed bool // reachable from a requested tensor in the forward graph
}

type gradientUses map[*tensor.Tensor]gradientUse

// Follow dependencies in recording order while computing gradient lifetimes.
// A frozen input can still carry gradients to a trainable ancestor. Propagate
// through every output conservatively, including checkpoints and multi-output
// ops. A reused pointer keeps its first appearance and any previous dependency.
func (uses gradientUses) record(n node, index int) {
	needed := false
	for _, x := range n.inputs {
		u := uses[x]
		if u.first == 0 {
			uses[x] = gradientUse{first: index}
		}
		needed = needed || u.needed
	}
	for _, x := range n.outputs {
		u := uses[x]
		if u.first == 0 {
			u.first = index
		}
		u.needed = u.needed || needed
		uses[x] = u
	}
}

func (t *Tape) dropConsumedGradients(firstUse gradientUses, values []*tensor.Tensor, index int) {
	for _, x := range values {
		if firstUse[x].first == index {
			delete(firstUse, x)
			delete(t.grads, x)
		}
	}
}
