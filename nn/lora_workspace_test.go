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

func ExampleLoRAWorkspace() {
	cpu, _ := backend.Get(backend.CPU)
	layer, _ := nn.NewLoRA(tensor.Ones(tensor.F32, tensor.Shape{3, 2}), 1, 2, 42)
	ws, _ := nn.NewLoRAWorkspace(cpu, layer, 4)
	y, _ := ws.Forward(tensor.Ones(tensor.F32, tensor.Shape{4, 3}))
	da, db, dx, _ := ws.Backward(nil, true)
	fmt.Println(y.Numel(), da.Numel(), db.Numel(), dx.Numel())
	// Output: 8 3 2 12
}

func TestLoRAWorkspace(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, shape := range [][4]int{{7, 19, 23, 3}, {16, 1024, 1024, 8}, {64, 512, 512, 16}, {128, 256, 256, 8}, {32, 512, 512, 32}} {
			m, in, out, r := shape[0], shape[1], shape[2], shape[3]
			t.Run(fmt.Sprintf("%v-%d-%d", name, m, r), func(t *testing.T) {
				matrix := func(h, w int) *tensor.Tensor {
					x := tensor.New(tensor.F32, tensor.Shape{h, w})
					for i := range x.Storage().F32() {
						x.Storage().F32()[i] = float32(i%127-63) / 2048
					}
					return x
				}
				l, err := nn.NewLoRA(matrix(in, out), r, float64(2*r), 42)
				if err != nil {
					t.Fatal(err)
				}
				l.A, l.B = matrix(in, r), matrix(r, out)
				ws, err := nn.NewLoRAWorkspace(be, l, m)
				if err != nil {
					t.Fatal(err)
				}
				x := matrix(m, in)
				for step := range 5 {
					needX := step%2 == 1
					var dy *tensor.Tensor
					if step >= 2 {
						l.Alpha = []float64{0, 0, -0.73, 0, 1.123}[step]
						l.B.Storage().F32()[0] += 0.125
						l.A.Storage().F32()[0] -= 0.25
						x, _ = matrix(in, m).Transpose(0, 1)
						dy, _ = matrix(out, m).Transpose(0, 1)
					}
					tape := autograd.NewTapeOn(be)
					want, err := l.Forward(tape.Context(), x)
					if err != nil {
						t.Fatal(err)
					}
					params := l.Params()
					if needX {
						params = append(params, x)
					}
					if dy == nil {
						err = tape.BackwardOnce(want, params)
					} else {
						err = tape.BackwardOnceGrad(want, dy, params)
					}
					if err != nil {
						t.Fatal(err)
					}
					y, err := ws.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					da, db, dx, err := ws.Backward(dy, needX)
					if err != nil {
						t.Fatal(err)
					}
					expected := []*tensor.Tensor{want, tape.Grad(l.A), tape.Grad(l.B), tape.Grad(x)}
					for j, got := range []*tensor.Tensor{y, da, db, dx} {
						ref := expected[j]
						if got == nil && ref == nil {
							continue
						}
						if got == nil || ref == nil || !got.Shape().Equal(ref.Shape()) {
							t.Fatalf("step %d output %d shape", step, j)
						}
						for i, v := range got.Storage().F32() {
							if math.Float32bits(v) != math.Float32bits(ref.Storage().F32()[i]) {
								t.Fatalf("step %d output %d index %d: %g want %g", step, j, i, v, ref.Storage().F32()[i])
							}
						}
					}
				}
			})
		}
	}
}

func TestLoRAWorkspaceGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	x := tensor.Ones(tensor.F32, tensor.Shape{4, 4})
	l, _ := nn.NewLoRA(tensor.OnesLike(x), 2, 1, 42)
	if _, err := nn.NewLoRAWorkspace(backend.Reference(), l, 4); err == nil {
		t.Fatal("accepted reference")
	}
	if _, err := nn.NewLoRAWorkspace(cpu, l, 0); err == nil {
		t.Fatal("accepted empty batch")
	}
	ws, err := nn.NewLoRAWorkspace(cpu, l, 4)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err = ws.Backward(nil, true); err == nil {
		t.Fatal("missing forward")
	}
	y, err := ws.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	_, _, dx, err := ws.Backward(y, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, err = ws.Backward(nil, true); err == nil {
		t.Fatal("repeated backward")
	}
	for _, bad := range []*tensor.Tensor{nil, y, dx, l.A, tensor.Ones(tensor.F64, x.Shape())} {
		if _, err = ws.Forward(bad); err == nil {
			t.Fatal("accepted invalid input")
		}
	}
	if _, err = ws.Forward(x); err != nil {
		t.Fatal(err)
	}
	alias := tensor.WrapFloat32(x.Shape(), dx.Storage().F32())
	if _, _, _, err = ws.Backward(alias, true); err == nil {
		t.Fatal("accepted overlapping cotangent")
	}
	l.A = tensor.OnesLike(l.A)
	if _, err = ws.Forward(x); err == nil {
		t.Fatal("stale transpose")
	}
}
