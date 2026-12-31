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

func ExampleDoRAWorkspace() {
	cpu, _ := backend.Get(backend.CPU)
	layer, _ := nn.NewDoRA(tensor.Ones(tensor.F32, tensor.Shape{3, 2}), 1, 2, 42)
	ws, _ := nn.NewDoRAWorkspace(cpu, layer, 4)
	y, _ := ws.Forward(tensor.Ones(tensor.F32, tensor.Shape{4, 3}))
	da, db, dm, dx, _ := ws.Backward(nil, true)
	fmt.Println(y.Numel(), da.Numel(), db.Numel(), dm.Numel(), dx.Numel())
	// Output: 8 3 2 2 12
}

func TestDoRAWorkspace(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, shape := range [][4]int{{7, 19, 23, 3}, {1, 21, 33, 5}, {16, 1024, 1024, 8}, {64, 512, 512, 16}, {128, 256, 256, 8}, {32, 512, 512, 32}} {
			m, in, out, r := shape[0], shape[1], shape[2], shape[3]
			t.Run(fmt.Sprintf("%v-%d-%d", name, m, r), func(t *testing.T) {
				matrix := func(h, w int) *tensor.Tensor {
					x := tensor.New(tensor.F32, tensor.Shape{h, w})
					for i := range x.Storage().F32() {
						x.Storage().F32()[i] = float32(i%127-63) / 2048
					}
					return x
				}
				l, err := nn.NewDoRA(matrix(in, out), r, float64(2*r), 42)
				if err != nil {
					t.Fatal(err)
				}
				l.A, l.B = matrix(in, r), matrix(r, out)
				ws, err := nn.NewDoRAWorkspace(be, l, m)
				if err != nil {
					t.Fatal(err)
				}
				x := matrix(m, in)
				for step := range 5 {
					needX := step%2 == 1
					var dy *tensor.Tensor
					if step >= 2 {
						l.Alpha = []float64{0, 0, -0.73, 0, 1.123}[step]
						l.M.Storage().F32()[0] -= 0.125
						// Replace a previously nonzero column to expose stale buffers.
						for i := range in {
							l.W.Storage().F32()[i*out+1] = 0
						}
						for i := range r {
							l.B.Storage().F32()[i*out+1] = 0
						}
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
					da, db, dm, dx, err := ws.Backward(dy, needX)
					if err != nil {
						t.Fatal(err)
					}
					expected := []*tensor.Tensor{want, tape.Grad(l.A), tape.Grad(l.B), tape.Grad(l.M), tape.Grad(x)}
					for j, got := range []*tensor.Tensor{y, da, db, dm, dx} {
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

func TestDoRAWorkspaceGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	x := tensor.Ones(tensor.F32, tensor.Shape{4, 4})
	l, _ := nn.NewDoRA(tensor.OnesLike(x), 2, 1, 42)
	if _, err := nn.NewDoRAWorkspace(backend.Reference(), l, 4); err == nil {
		t.Fatal("accepted reference")
	}
	if _, err := nn.NewDoRAWorkspace(cpu, l, 0); err == nil {
		t.Fatal("accepted empty batch")
	}
	ws, err := nn.NewDoRAWorkspace(cpu, l, 4)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, err = ws.Backward(nil, true); err == nil {
		t.Fatal("missing forward")
	}
	y, err := ws.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, dx, err := ws.Backward(y, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, err = ws.Backward(nil, true); err == nil {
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
	if _, _, _, _, err = ws.Backward(alias, true); err == nil {
		t.Fatal("accepted overlapping cotangent")
	}
	l.A = tensor.OnesLike(l.A)
	if _, err = ws.Forward(x); err == nil {
		t.Fatal("stale transpose")
	}
}
