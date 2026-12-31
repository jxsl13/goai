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

func TestExpertProductScratch(t *testing.T) {
	var scratch []float32
	for _, size := range []int{17, 3, 33} {
		shape := tensor.Shape{size, 3}
		act, up := tensor.Full(tensor.F32, shape, 2), tensor.Full(tensor.F32, shape, -3)
		out := tensor.New(tensor.F32, shape)
		g := tensor.Full(tensor.F32, shape, 5)
		tape := Tape{grads: map[*tensor.Tensor]*tensor.Tensor{out: g}}
		uses := requestedGradients(1, []*tensor.Tensor{act, up}, nil)
		n := node{op: backend.OpMul, inputs: []*tensor.Tensor{act, up}, outputs: []*tensor.Tensor{out}}
		if !tape.expertProduct(n, uses, &scratch) || tape.grads[up] != g {
			t.Fatal("expected private gradient reuse")
		}
		for x, want := range map[*tensor.Tensor]float32{act: 2, up: -3, tape.grads[act]: -15, tape.grads[up]: 10} {
			if !x.Shape().Equal(shape) {
				t.Fatalf("got shape %v want %v", x.Shape(), shape)
			}
			for _, v := range x.Storage().F32() {
				if v != want {
					t.Fatalf("got %g want %g", v, want)
				}
			}
		}
		n.inputs[1] = tensor.Ones(tensor.F32, tensor.Shape{1, 3})
		if tape.expertProduct(n, uses, &scratch) {
			t.Fatal("broadcast needs reduction")
		}
	}
}
