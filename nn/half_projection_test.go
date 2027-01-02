package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfSwiGLUTraining(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		layer := nn.NewSwiGLU(dt, 64, 160, 91)
		x := tensor.Randn(dt, 22, tensor.Shape{32, 64})
		g := tensor.Randn(dt, 37, x.Shape())
		requested := append(layer.Params(), x)
		run := func(be backend.Backend) []*tensor.Tensor {
			tape := autograd.NewTapeOn(be)
			y, err := layer.Forward(tape.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			if err := tape.BackwardOnceGrad(y, g, requested); err != nil {
				t.Fatal(err)
			}
			result := []*tensor.Tensor{y}
			for _, p := range requested {
				result = append(result, tape.Grad(p))
			}
			return result
		}
		got, want := run(cpu), run(backend.Reference())
		for i, p := range want {
			if p == nil || got[i] == nil || got[i].Dtype() != dt || !got[i].Shape().Equal(p.Shape()) {
				t.Fatalf("tensor %d layout", i)
			}
			for j, w := range p.Storage().U16()[:p.Numel()] {
				if v := got[i].Storage().U16()[j]; v != w {
					t.Fatalf("%v tensor %d at %d got %04x want %04x", dt, i, j, v, w)
				}
			}
		}
	}
}
