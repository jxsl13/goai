// Package autograd is layer L2: tape-based reverse-mode automatic
// differentiation (ADR-0006). A Tape implements backend.Recorder, so any op
// executed through a recording context (tape.Context()) is captured without any
// change to L1 kernels (§T5 seam). Backward walks the tape in reverse and
// applies per-op VJP rules from the registry (vjp.go, filled by §T14).
package autograd

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// node is one recorded forward op. A node with a non-nil ckpt is a gradient-checkpoint segment
// (§T162): its intermediate activations were NOT retained on the forward pass and are
// rematerialized by re-running ckpt.fn during backward (see checkpoint.go).
type node struct {
	op      backend.Op
	inputs  []*tensor.Tensor
	outputs []*tensor.Tensor
	attrs   backend.Attrs
	ckpt    *checkpoint
}

// Tape records forward ops and computes gradients on Backward. Gradients are
// keyed by tensor pointer (ADR-0006). Not safe for concurrent recording.
type Tape struct {
	nodes   []node
	grads   map[*tensor.Tensor]*tensor.Tensor
	backend backend.Backend  // backend for forward (via Context) + backward (exec)
	exec    *backend.Context // non-recording context for backward computation

	anomaly    bool  // anomaly-detection mode (anomaly.go); off by default
	anomalyErr error // first forward-pass anomaly; surfaced by Err and Backward*

	hooks     map[*tensor.Tensor][]GradHook // per-tensor gradient hooks (hooks.go); nil until first RegisterGradHook
	hookOrder []*tensor.Tensor              // hooked tensors in first-registration order (deterministic leaf firing)
	hookFired map[*tensor.Tensor]bool       // per-backward: hooked tensors whose firing point the walk already passed
}

// NewTape returns an empty tape executing on the default backend. Options
// (e.g. [WithAnomalyDetection]) configure the tape.
func NewTape(opts ...TapeOption) *Tape { return NewTapeOn(backend.Default(), opts...) }

// NewTapeOn returns a tape whose forward AND backward ops dispatch to b (§T30:
// pass the metal/CUDA backend to run the heavy GEMMs of training on the GPU;
// ops b lacks fall back to the reference/cpu backend via Execute, §I4).
func NewTapeOn(b backend.Backend, opts ...TapeOption) *Tape {
	t := &Tape{backend: b, exec: backend.NewContext().WithBackend(b)}
	for _, opt := range opts {
		opt(t)
	}
	return t
}

// Context returns a recording context on the tape's backend: ops executed
// through it are taped and run on that backend (GPU when set).
func (t *Tape) Context() *backend.Context {
	return backend.NewContext().WithBackend(t.backend).WithRecorder(t)
}

// Record implements backend.Recorder; Execute calls it after each forward op.
// In anomaly mode ([WithAnomalyDetection]) it additionally scans the op's
// outputs for NaN/±Inf; a hit is stored (first wins) because Recorder cannot
// return an error — see [Tape.Err] and anomaly.go.
func (t *Tape) Record(op backend.Op, inputs, outputs []*tensor.Tensor, attrs backend.Attrs) {
	// A rollout buffer can be reused before backward. Retain the original
	// token boundaries so gradients cannot move between responses.
	if op == backend.OpGSPO {
		if a, ok := attrs.(backend.GSPOAttrs); ok {
			a.Lengths = append([]int(nil), a.Lengths...)
			attrs = a
		}
	}
	t.nodes = append(t.nodes, node{op: op, inputs: inputs, outputs: outputs, attrs: attrs})
	if t.anomaly && t.anomalyErr == nil {
		t.anomalyErr = t.checkForward(len(t.nodes)-1, op, inputs, outputs)
	}
}

// Len returns the number of recorded ops (test/introspection).
func (t *Tape) Len() int { return len(t.nodes) }

// Backward computes gradients of out with respect to every taped tensor,
// seeding ∂out/∂out = 1 (ones of out's shape, ADR-0006). Backward ops run in a
// non-recording context — the tape does not grow. It is an error if a needed op
// has no registered VJP.
//
// Each call REPLACES the tape's gradient map: gradients from a previous
// Backward/BackwardScaled/BackwardGrad on the same tape are discarded, not
// added to. To accumulate gradients across several backward passes (micro-
// batching), sum the per-call [Tape.Grad] results into your own buffers —
// [github.com/jxsl13/goai/nn.GradAccumulator] does exactly that.
//
// Backward is BackwardGrad with a ones cotangent.
func (t *Tape) Backward(out *tensor.Tensor) error {
	return t.BackwardGrad(out, scaledLike(out, 1))
}

// BackwardScaled is Backward with the output cotangent seeded to `scale` instead
// of 1 — the loss-scaling primitive for mixed-precision training (Micikevicius
// et al. 2018 §3): every gradient is scaled by `scale`, keeping small values out
// of the fp16 underflow range. Callers unscale by 1/scale before the optimizer
// step (see nn.MixedPrecision). Mathematically identical to scaling the loss.
func (t *Tape) BackwardScaled(out *tensor.Tensor, scale float64) error {
	return t.BackwardGrad(out, scaledLike(out, scale))
}

// BackwardGrad computes gradients of out with an explicit output cotangent —
// the general vector-Jacobian-product (VJP) primitive. Where [Tape.Backward]
// answers "how does each input move the (scalar) loss?", BackwardGrad answers
// "how does each input move the specific output direction c?": for a forward
// map y = f(x) it computes ∂(c·y)/∂x = Jᶠ(x)ᵀ·c, pulling a covector c in
// OUTPUT space back to gradients in every INPUT space. It is the tape
// counterpart of PyTorch's y.backward(gradient=c) and the function JAX's
// vjp returns.
//
// For the newcomer: Backward asks the tape "what nudges reduce this one final
// number?". Sometimes the final result is not one number but many (say, a
// whole row of activations), and you care about a particular weighted
// combination of them. The cotangent c holds those weights: BackwardGrad(y, c)
// gives exactly the gradients Backward would give for the single number
// sum(y⊙c), without your having to build that product into the graph.
//
// The cotangent must match out's dtype and shape. As with Backward, the call
// replaces the tape's gradient map, and the seeded cotangent itself becomes
// Grad(out) (the tensor is referenced, not copied — do not mutate it until
// the gradients have been consumed).
func (t *Tape) BackwardGrad(out *tensor.Tensor, cotangent *tensor.Tensor) error {
	if cotangent == nil {
		return fmt.Errorf("autograd: BackwardGrad: nil cotangent")
	}
	if cotangent.Dtype() != out.Dtype() {
		return fmt.Errorf("autograd: BackwardGrad: cotangent dtype %v != output dtype %v", cotangent.Dtype(), out.Dtype())
	}
	if !cotangent.Shape().Equal(out.Shape()) {
		return fmt.Errorf("autograd: BackwardGrad: cotangent shape %v != output shape %v", cotangent.Shape(), out.Shape())
	}
	if t.anomalyErr != nil {
		return t.anomalyErr // a forward-pass anomaly must never be silently swallowed
	}
	t.grads = map[*tensor.Tensor]*tensor.Tensor{out: cotangent}
	return t.runBackward()
}

// runBackward walks the tape in reverse applying each node's VJP (or, for a checkpoint node,
// rematerializing its activations), assuming t.grads is already seeded with the output cotangents.
// Split out from backward so a checkpoint's recomputation sub-tape can be driven with a
// pre-seeded, multi-output gradient map.
func (t *Tape) runBackward() error {
	return t.walkBackward(nil)
}

func (t *Tape) walkBackward(firstUse gradientUses) error {
	if t.hooks != nil {
		t.hookFired = make(map[*tensor.Tensor]bool, len(t.hooks))
	}
	for i := len(t.nodes) - 1; i >= 0; i-- {
		n := t.nodes[i]
		if firstUse != nil {
			if n.op == backend.OpEmbed && i > 0 && t.nodes[i-1].op == backend.OpEmbed && !t.anomaly {
				if count, err := t.backwardGatherGroup(i, firstUse); err != nil {
					return err
				} else if count > 0 {
					i -= count - 1
					continue
				}
			}
			t.nodes[i] = node{}
		}
		if err := t.backwardNode(i, n, firstUse); err != nil {
			return err
		}
		if firstUse != nil {
			t.dropConsumedGradients(firstUse, n.inputs, i+1)
			t.dropConsumedGradients(firstUse, n.outputs, i+1)
			if (n.op == backend.OpConcat || n.op == backend.OpRoutedCombine) && !t.anomaly && t.hooks == nil {
				experts := n.inputs
				if n.op == backend.OpRoutedCombine {
					experts = experts[2:]
				}
				count, err := t.backwardExperts(i, experts, firstUse)
				if err != nil {
					return err
				}
				i -= count
			}
		}
	}
	// Leaf tensors have no producer node; their gradients are final only now,
	// at the end of the walk — fire their hooks here (hooks.go).
	if t.hooks != nil {
		return t.fireLeafHooks()
	}
	return nil
}

func (t *Tape) backwardNode(i int, n node, firstUse gradientUses) error {
	// All consumers of the node's outputs have already contributed their
	// gradients. Output hooks can replace the final cotangents before the VJP.
	if t.hooks != nil {
		if err := t.fireOutputHooks(i, n); err != nil {
			return err
		}
	}
	if n.ckpt != nil {
		return t.backwardCheckpoint(n, firstUse)
	}
	if len(n.outputs) > 1 {
		return t.backwardMulti(i, n)
	}
	gout := t.grads[n.outputs[0]]
	if gout == nil {
		return nil
	}
	rule, ok := vjps[n.op]
	if !ok {
		return fmt.Errorf("autograd: no VJP registered for op %v", n.op)
	}
	// Only consuming walks know all requested gradients. Hooked walks
	// have no dependency map, and anomaly checks need the full VJP.
	if firstUse != nil && !t.anomaly {
		switch n.op {
		case backend.OpIA3:
			needX, needScale := firstUse[n.inputs[0]].needed, firstUse[n.inputs[1]].needed
			if !needX && !needScale {
				return nil
			}
			return t.accumulateGrads(n, ia3Grad(n.inputs, gout, needX, needScale))
		case backend.OpAdd:
			// A residual connection need not send a gradient back into
			// a frozen branch. Preserve any broadcast reduction on the live side.
			a, b := n.inputs[0], n.inputs[1]
			needA, needB := firstUse[a].needed, firstUse[b].needed
			if !needA && !needB {
				return nil
			}
			if needA != needB {
				if needB {
					a = b
				}
				return t.accumulate(a, bcastReduce(gout, a.Shape()))
			}
		case backend.OpMul:
			// A constant dropout mask or frozen scale needs no product
			// or broadcast reduction. A requested ancestor still does.
			a, b := n.inputs[0], n.inputs[1]
			needA, needB := firstUse[a].needed, firstUse[b].needed
			if !needA && !needB {
				return nil
			}
			if needA != needB {
				if needB {
					a, b = b, a
				}
				g, err := exec1(t.exec, backend.OpMul, gout, b)
				if err != nil {
					return fmt.Errorf("autograd: VJP %v: %w", n.op, err)
				}
				return t.accumulate(a, bcastReduce(g, a.Shape()))
			}
		case backend.OpMatMul:
			needA := firstUse[n.inputs[0]].needed
			needB := firstUse[n.inputs[1]].needed
			if !needA || !needB {
				return t.backwardFrozenMatMul(n, gout, needA, needB)
			}
		case backend.OpGKD:
			// The first input is the teacher distribution. A training
			// graph may share its ancestors with the student.
			if !firstUse[n.inputs[0]].needed {
				if !firstUse[n.inputs[1]].needed {
					return nil
				}
				attrs, _ := n.attrs.(backend.GKDAttrs)
				attrs.StudentOnly = true
				grads, err := backend.Execute(t.exec, backend.OpGKDBackward, []*tensor.Tensor{n.inputs[0], n.inputs[1], gout}, attrs)
				if err != nil {
					return fmt.Errorf("autograd: student GKD gradient: %w", err)
				}
				return t.accumulate(n.inputs[1], grads[0])
			}
		case backend.OpTiedProjection:
			x, table := n.inputs[0], n.inputs[1]
			use := firstUse[table]
			grads, err := tiedGrad(t.exec, n.inputs, gout, firstUse[x].needed, use.needed)
			if err != nil {
				return fmt.Errorf("autograd: VJP %v: %w", n.op, err)
			}
			if use.gather == tiedGather && t.grads[table] == nil && grads[1] != nil {
				use.gather = privateProjection
				firstUse[table] = use
			}
			return t.accumulateGrads(n, grads)
		case backend.OpTranspose:
			// The transpose VJP always creates an independent buffer.
			// A pre-existing seed must instead be treated as borrowed.
			table := n.inputs[0]
			if use := firstUse[table]; use.gather == tiedGather && t.grads[table] == nil {
				use.gather = privateProjection
				firstUse[table] = use
			}
		case backend.OpEmbed:
			// Indices are non-differentiable. A frozen table with no
			// trainable ancestor needs no vocabulary-sized scatter.
			use := firstUse[n.inputs[0]]
			if !use.needed {
				return nil
			}
			if use.gather == sharedGather || use.gather == privateScatter || use.gather == privateProjection {
				if handled, err := t.sharedScatter(n, gout, firstUse, use); handled {
					return err
				}
			}
		}
	}
	gins, err := rule(t.exec, n.inputs, n.outputs, n.attrs, gout)
	if err != nil {
		return fmt.Errorf("autograd: VJP %v: %w", n.op, err)
	}
	if t.anomaly {
		if err := t.checkBackward(i, n, []*tensor.Tensor{gout}, gins); err != nil {
			return err
		}
	}
	return t.accumulateGrads(n, gins)
}

// backwardMulti applies a multi-output op's VJP, gathering every output cotangent
// (a zero tensor where the output did not reach the loss). Skipped when no output
// influences the loss. i is the node's tape index (anomaly reporting).
func (t *Tape) backwardMulti(i int, n node) error {
	gouts := make([]*tensor.Tensor, len(n.outputs))
	any := false
	for j, o := range n.outputs {
		if g := t.grads[o]; g != nil {
			gouts[j] = g
			any = true
		} else {
			gouts[j] = tensor.New(o.Dtype(), o.Shape()) // zero cotangent for an unused output
		}
	}
	if !any {
		return nil // this node does not influence `out`
	}
	rule, ok := vjpsMulti[n.op]
	if !ok {
		return fmt.Errorf("autograd: no multi-output VJP registered for op %v", n.op)
	}
	gins, err := rule(t.exec, n.inputs, n.outputs, n.attrs, gouts)
	if err != nil {
		return fmt.Errorf("autograd: multi-output VJP %v: %w", n.op, err)
	}
	if t.anomaly {
		if err := t.checkBackward(i, n, gouts, gins); err != nil {
			return err
		}
	}
	return t.accumulateGrads(n, gins)
}

// accumulateGrads adds each returned input gradient into the tape (nil = a
// non-differentiable input slot), validating the count.
func (t *Tape) accumulateGrads(n node, gins []*tensor.Tensor) error {
	if len(gins) != len(n.inputs) {
		return fmt.Errorf("autograd: VJP %v returned %d grads for %d inputs", n.op, len(gins), len(n.inputs))
	}
	for k, gin := range gins {
		if gin == nil {
			continue // non-differentiable input slot
		}
		if err := t.accumulate(n.inputs[k], gin); err != nil {
			return err
		}
	}
	return nil
}

// Grad returns the gradient of the last Backward target w.r.t. x, or nil if x
// was not reached.
//
// Gradients are keyed by *tensor.Tensor POINTER identity (ADR-0006): x must be
// the very Tensor value that participated in the taped forward, not a copy.
// In particular, a view (reshape/slice/transpose result) and its base share
// storage but are distinct pointers — the tape does NOT unify them, so a
// gradient stored for a view is not visible through the base tensor (and vice
// versa); query the exact tensor you fed to the recorded op.
func (t *Tape) Grad(x *tensor.Tensor) *tensor.Tensor { return t.grads[x] }

// accumulate adds g into the stored gradient of x (sum at fan-out points).
func (t *Tape) accumulate(x *tensor.Tensor, g *tensor.Tensor) error {
	prev := t.grads[x]
	if prev == nil {
		t.grads[x] = g
		return nil
	}
	sum, err := backend.Execute(t.exec, backend.OpAdd, []*tensor.Tensor{prev, g}, nil)
	if err != nil {
		return fmt.Errorf("autograd: grad accumulate: %w", err)
	}
	t.grads[x] = sum[0]
	return nil
}

// Variable pairs a value tensor with the tape that tracks it — a small
// convenience for user code.
type Variable struct {
	Value *tensor.Tensor // the wrapped forward-pass value tensor
	tape  *Tape
}

// Var wraps x as a Variable on this tape.
func (t *Tape) Var(x *tensor.Tensor) *Variable { return &Variable{Value: x, tape: t} }

// Grad returns the gradient computed for this variable by the last Backward.
func (v *Variable) Grad() *tensor.Tensor { return v.tape.Grad(v.Value) }

// scaledLike returns a tensor of x's dtype/shape filled with v.
func scaledLike(x *tensor.Tensor, v float64) *tensor.Tensor {
	return tensor.Full(x.Dtype(), x.Shape(), v)
}
