package autograd

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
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
	firstUse := requestedGradients(len(t.nodes), inputs, nil)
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
		firstUse.trace(t.nodes)
		err = t.walkBackward(firstUse)
	}
	if err != nil {
		t.grads = nil
		return err
	}
	for x := range t.grads {
		if firstUse[x].first != retainGradient {
			delete(t.grads, x)
		}
	}
	return nil
}

// An embedding accumulator may be mutated only if this walk created
// it and the table is a leaf used only for lookups and at most one
// output projection.
type gatherUse uint8

const (
	noGather gatherUse = iota
	singleGather
	sharedGather
	tiedGather // lookups followed by one output projection
	otherUse
	privateProjection // fresh output gradient, not yet added to a scatter
	privateScatter
)

type gradientUse struct {
	first  int  // one-based first appearance, -1 for a requested gradient
	needed bool // reachable from a requested tensor in the forward graph
	gather gatherUse
}

type gradientUses map[*tensor.Tensor]gradientUse

const retainGradient = -1

// A checkpoint's private tape retains only boundary gradients that
// lead back to requested tensors in its parent. A nil parent denotes
// the top-level request.
func requestedGradients(nodes int, inputs []*tensor.Tensor, parent gradientUses) gradientUses {
	uses := make(gradientUses, nodes+len(inputs))
	for _, x := range inputs {
		if parent == nil || parent[x].needed {
			uses[x] = gradientUse{first: retainGradient, needed: true}
		}
	}
	return uses
}

func (uses gradientUses) trace(nodes []node) {
	for i, n := range nodes {
		uses.record(n, i+1)
	}
}

func (uses gradientUses) needsAny(inputs []*tensor.Tensor) bool {
	for _, x := range inputs {
		if uses[x].needed {
			return true
		}
	}
	return false
}

// Follow dependencies in recording order while computing gradient lifetimes.
// A frozen input can still carry gradients to a trainable ancestor. Propagate
// through every output conservatively, including checkpoints and multi-output
// ops. A reused pointer keeps its first appearance and any previous dependency.
func (uses gradientUses) record(n node, index int) {
	needed := false
	for k, x := range n.inputs {
		u := uses[x]
		old := u
		if u.first == 0 {
			u.first = index
		}
		projection := (k == 0 && n.op == backend.OpTranspose) || (k == 1 && n.op == backend.OpTiedProjection)
		switch {
		case k == 0 && n.op == backend.OpEmbed && u.gather <= sharedGather:
			if u.gather == noGather {
				u.gather = singleGather
			} else {
				u.gather = sharedGather
			}
		case projection && (u.gather == singleGather || u.gather == sharedGather):
			u.gather = tiedGather
		default:
			u.gather = otherUse
		}
		if old != u {
			uses[x] = u
		}
		needed = needed || u.needed
	}
	for _, x := range n.outputs {
		u := uses[x]
		if u.first == 0 {
			u.first = index
		}
		u.gather = otherUse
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
