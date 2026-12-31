package autograd

import (
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

const expertOps = 5

type expertBranch struct {
	inputs, grads [4]*tensor.Tensor
	err           error
}

// matchExpert recognizes one SwiGLU following its routed token gather.
// All intermediates must be private, with only the final projection
// seeded by the concat. Decline requested intermediates and shared inputs.
func (t *Tape) matchExpert(start, groupStart, gatherIndex int, output *tensor.Tensor, uses gradientUses, branch *expertBranch) bool {
	gather := t.nodes[gatherIndex]
	if gather.op != backend.OpEmbed || len(gather.outputs) != 1 {
		return false
	}
	ops := t.nodes[start : start+expertOps]
	for i, op := range [...]backend.Op{backend.OpMatMul, backend.OpSiLU, backend.OpMatMul, backend.OpMul, backend.OpMatMul} {
		n := ops[i]
		arity := 2
		if op == backend.OpSiLU {
			arity = 1
		}
		if n.op != op || n.ckpt != nil || len(n.inputs) != arity || len(n.outputs) != 1 || uses[n.outputs[0]].first != start+i+1 {
			return false
		}
		if (t.grads[n.outputs[0]] != nil) != (i == expertOps-1) {
			return false
		}
	}
	x := gather.outputs[0]
	if ops[0].inputs[0] != x || ops[1].inputs[0] != ops[0].outputs[0] || ops[2].inputs[0] != x ||
		ops[3].inputs[0] != ops[1].outputs[0] || ops[3].inputs[1] != ops[2].outputs[0] ||
		ops[4].inputs[0] != ops[3].outputs[0] || ops[4].outputs[0] != output {
		return false
	}
	if t.grads[x] != nil || uses[x].first != gatherIndex+1 {
		return false
	}
	branch.inputs = [4]*tensor.Tensor{x, ops[0].inputs[1], ops[2].inputs[1], ops[4].inputs[1]}
	for j, k := range [...]int{0, 2, 4} {
		w := ops[k].inputs[1]
		// A value produced by an earlier branch would have its first use
		// inside this region. Reject weights that come from any of the
		// gathers or other experts. Requested intermediates already failed
		// the exact first-use checks on the producer nodes.
		if u := uses[w].first; u > groupStart && u != start+k+1 {
			return false
		}
		for _, prev := range branch.inputs[:j+1] {
			if prev == w {
				return false
			}
		}
	}
	return true
}

// backwardExperts runs after concat backward. Workers read only the
// dependency map for these three supported operations, and each owns its
// temporary gradients. Merge into the tape in the usual reverse order.
func (t *Tape) backwardExperts(end int, outputs []*tensor.Tensor, uses gradientUses) (int, error) {
	count := len(outputs)
	if count < 4 || count > end/(expertOps+1) ||
		!hostmoe.SupportsPackedRouting(t.exec, outputs[0]) ||
		(outputs[0].Dtype() != tensor.F32 && runtime.GOMAXPROCS(0) == 1) {
		return 0, nil
	}
	first := end - count*expertOps
	if t.nodes[first-count].op != backend.OpEmbed {
		return 0, nil
	}
	branches := make([]expertBranch, count)
	for i, out := range outputs {
		if !t.matchExpert(first+i*expertOps, first-count, first-count+i, out, uses, &branches[i]) {
			return 0, nil
		}
	}
	parallel.Rows(count, func(lo, hi int) {
		scratch := expertProducts.Get().(*[]float32)
		defer func() {
			// Avoid retaining more than 1 MiB per pooled buffer.
			if cap(*scratch) <= 1<<18 {
				expertProducts.Put(scratch)
			}
		}()
		local := Tape{backend: t.backend, exec: t.exec, grads: make(map[*tensor.Tensor]*tensor.Tensor, 9)}
		for i := lo; i < hi; i++ {
			clear(local.grads)
			branch := &branches[i]
			local.grads[outputs[i]] = t.grads[outputs[i]]
			start := first + i*expertOps
			for j := start + expertOps - 1; j >= start; j-- {
				if t.nodes[j].op == backend.OpMul && local.expertProduct(t.nodes[j], uses, scratch) {
					continue
				}
				if err := local.backwardNode(j, t.nodes[j], uses); err != nil {
					branch.err = err
					break
				}
			}
			for k, x := range branch.inputs {
				branch.grads[k] = local.grads[x]
			}
		}
	})
	for i := count - 1; i >= 0; i-- {
		branch := &branches[i]
		if branch.err != nil {
			return 0, branch.err
		}
		for k := len(branch.inputs) - 1; k >= 0; k-- {
			if g := branch.grads[k]; g != nil {
				if err := t.accumulate(branch.inputs[k], g); err != nil {
					return 0, err
				}
			}
		}
		start := first + i*expertOps
		for j := start + expertOps - 1; j >= start; j-- {
			n := t.nodes[j]
			t.dropConsumedGradients(uses, n.inputs, j+1)
			t.dropConsumedGradients(uses, n.outputs, j+1)
			t.nodes[j] = node{}
		}
	}
	return count * expertOps, nil
}

var expertProducts = sync.Pool{New: func() any { return new([]float32) }}

// expertProduct consumes the private result of the down projection VJP.
// matchExpert excludes requested intermediates and existing contributions,
// and the concrete CPU matmul returns fresh storage. Save dAct before
// replacing dHidden with dUp. Only SiLU backward reads the borrowed dAct,
// and it completes before this worker can start the next branch.
func (t *Tape) expertProduct(n node, uses gradientUses, scratch *[]float32) bool {
	g := t.grads[n.outputs[0]]
	if g == nil || g.Dtype() != tensor.F32 || g.Device() != tensor.CPU() || g.Offset() != 0 || !g.IsContiguous() {
		return false
	}
	for _, x := range n.inputs {
		if x.Dtype() != tensor.F32 || x.Device() != tensor.CPU() || !x.Shape().Equal(g.Shape()) || !x.IsContiguous() || x.Offset() != 0 {
			return false
		}
	}
	act, up := n.inputs[0], n.inputs[1]
	size := g.Numel()
	dh := g.Storage().F32()[:size]
	needAct, needUp := uses[act].needed, uses[up].needed
	if needAct && !needUp {
		simd.MulF32(dh, dh, up.Storage().F32())
		t.grads[act] = g
		return true
	}
	if needAct {
		if cap(*scratch) < size {
			*scratch = make([]float32, size)
		}
		da := (*scratch)[:size]
		simd.MulF32(da, dh, up.Storage().F32())
		t.grads[act] = tensor.WrapFloat32(g.Shape(), da)
	}
	if needUp {
		simd.MulF32(dh, dh, act.Storage().F32())
		t.grads[up] = g
	}
	return true
}
