package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleSwiGLUWorkspace() {
	cpu, _ := backend.Get(backend.CPU)
	layer := nn.NewSwiGLU(tensor.BF16, 8, 16, 11)
	work, err := nn.NewSwiGLUWorkspace(cpu, layer, 4)
	if err != nil {
		panic(err)
	}
	y, err := work.Forward(tensor.Ones(tensor.BF16, tensor.Shape{4, 8}))
	if err != nil {
		panic(err)
	}
	gate, up, down, dx, err := work.Backward(nil, true)
	if err != nil {
		panic(err)
	}
	fmt.Println(y.Numel(), gate.Numel(), up.Numel(), down.Numel(), dx.Numel())
	// Output: 32 128 128 128 32
}

func TestSwiGLUWorkspace(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		sizes := [][3]int{{7, 19, 23}, {32, 128, 384}, {128, 256, 768}}
		if dt == tensor.F32 || dt == tensor.F64 {
			// Cross the native parallel gradient threshold on supported hosts.
			sizes = append(sizes, [3]int{256, 256, 768})
		}
		for _, size := range sizes {
			m, k, n := size[0], size[1], size[2]
			t.Run(fmt.Sprintf("%v-%d", dt, m), func(t *testing.T) {
				l := nn.NewSwiGLU(dt, k, n, 51)
				w, err := nn.NewSwiGLUWorkspace(cpu, l, m)
				if err != nil {
					t.Fatal(err)
				}
				check := func(got, want *tensor.Tensor) {
					t.Helper()
					if got == nil || want == nil || got.Dtype() != dt || !got.Shape().Equal(want.Shape()) {
						t.Fatal("wrong layout")
					}
					for j := range got.Numel() {
						idx := tensor.Unravel(j, got.Shape())
						if math.Float64bits(got.AtF64(idx...)) != math.Float64bits(want.AtF64(idx...)) {
							t.Fatalf("at %v got %.17g want %.17g", idx, got.AtF64(idx...), want.AtF64(idx...))
						}
					}
				}
				for step := range 4 {
					l.Wgate.SetF64(float64(step)/17, 0, 0)
					x := tensor.Randn(dt, uint64(7+step), tensor.Shape{m, k})
					if step == 1 {
						x, err = tensor.Randn(dt, 19, tensor.Shape{k, m}).Transpose(0, 1)
						if err != nil {
							t.Fatal(err)
						}
					}
					tape := autograd.NewTapeOn(cpu)
					ref, err := l.Forward(tape.Context(), x)
					if err != nil {
						t.Fatal(err)
					}
					y, err := w.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					check(y, ref)
					seed := tensor.Randn(dt, 93, x.Shape())
					dy := seed
					if step == 0 {
						dy = nil
						seed = tensor.Ones(dt, x.Shape())
					}
					if step == 2 {
						dy = y
						seed = ref
					}
					requested := append(l.Params(), x)
					if err := tape.BackwardOnceGrad(ref, seed, requested); err != nil {
						t.Fatal(err)
					}
					needInput := step == 1 || step == 2
					gate, up, down, dx, err := w.Backward(dy, needInput)
					if err != nil {
						t.Fatal(err)
					}
					check(y, ref)
					for i, v := range []*tensor.Tensor{gate, up, down} {
						check(v, tape.Grad(requested[i]))
					}
					if needInput {
						check(dx, tape.Grad(x))
					} else if dx != nil {
						t.Fatal("unrequested input gradient")
					}
					if _, _, _, _, err := w.Backward(nil, true); err == nil {
						t.Fatal("replayed consumed pass")
					}
				}
			})
		}
	}
}

func TestSwiGLUWorkspaceGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	layer := nn.NewSwiGLU(tensor.F32, 8, 8, 81)
	x := tensor.Ones(tensor.F32, tensor.Shape{8, 8})
	if _, err := nn.NewSwiGLUWorkspace(backend.Reference(), layer, 8); err == nil {
		t.Fatal("accepted unsupported backend")
	}
	if _, err := nn.NewSwiGLUWorkspace(cpu, layer, 0); err == nil {
		t.Fatal("accepted zero rows")
	}
	w, err := nn.NewSwiGLUWorkspace(cpu, layer, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Forward(layer.Wgate); err == nil {
		t.Fatal("accepted aliased input")
	}
	y, err := w.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Forward(y); err == nil {
		t.Fatal("accepted stale output")
	}
	if _, _, _, _, err := w.Backward(nil, true); err == nil {
		t.Fatal("stale forward")
	}
	if _, err := w.Forward(x); err != nil {
		t.Fatal(err)
	}
	_, _, _, dx, err := w.Backward(nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Forward(x); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, err := w.Backward(tensor.WrapFloat32(dx.Shape(), dx.Storage().F32()), true); err == nil {
		t.Fatal("accepted overlapping cotangent")
	}
	if _, err := w.Forward(x); err != nil {
		t.Fatal(err)
	}
	layer.Wup = layer.Wgate
	if _, _, _, _, err := w.Backward(nil, true); err == nil {
		t.Fatal("accepted replacement weight")
	}
	if _, err := nn.NewSwiGLUWorkspace(cpu, layer, 8); err == nil {
		t.Fatal("accepted shared weights")
	}
}
