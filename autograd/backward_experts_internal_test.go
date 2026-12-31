package autograd

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestExpertBranchGuards(t *testing.T) {
	for _, mode := range []string{"independent", "requested", "external", "aliased", "dependent", "gathered-weight", "other-op"} {
		t.Run(mode, func(t *testing.T) {
			value := func() *tensor.Tensor { return tensor.Ones(tensor.F32, tensor.Shape{4, 4}) }
			tape := &Tape{grads: make(map[*tensor.Tensor]*tensor.Tensor)}
			add := func(op backend.Op, in ...*tensor.Tensor) *tensor.Tensor {
				y := value()
				tape.Record(op, in, []*tensor.Tensor{y}, nil)
				return y
			}
			x0 := add(backend.OpEmbed, value(), value())
			x := add(backend.OpEmbed, value(), value())
			g0 := add(backend.OpMatMul, x0, value())
			a0 := add(backend.OpSiLU, g0)
			up0 := add(backend.OpMatMul, x0, value())
			h0 := add(backend.OpMul, a0, up0)
			add(backend.OpMatMul, h0, value())
			start := len(tape.nodes)
			gate, up := value(), value()
			switch mode {
			case "aliased":
				up = gate
			case "dependent":
				up = h0
			case "gathered-weight":
				up = x0
			}
			g := add(backend.OpMatMul, x, gate)
			a := add(backend.OpSiLU, g)
			u := add(backend.OpMatMul, x, up)
			h := add(backend.OpMul, a, u)
			y := add(backend.OpMatMul, h, value())
			tape.grads[y] = value()
			var requested []*tensor.Tensor
			switch mode {
			case "requested":
				requested = []*tensor.Tensor{a}
			case "external":
				tape.grads[h] = value()
			case "other-op":
				tape.nodes[start+1].op = backend.OpSigmoid
			}
			uses := requestedGradients(len(tape.nodes), requested, nil)
			uses.trace(tape.nodes)
			if got := tape.matchExpert(start, 0, 1, y, uses, &expertBranch{}); got != (mode == "independent") {
				t.Fatalf("accepted=%v", got)
			}
		})
	}
}
