package nn_test

import (
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleQLoRAWorkspace() {
	cpu, _ := backend.Get(backend.CPU)
	q, _ := nn.NewQLoRA(tensor.Ones(tensor.F32, tensor.Shape{4, 3}), 64, 2, 4, 42)
	ws, _ := nn.NewQLoRAWorkspace(cpu, q, 8, nil)
	y, _ := ws.Forward(tensor.Ones(tensor.F32, tensor.Shape{8, 4}))
	a, b, dx, _ := ws.Backward(nil, true)
	fmt.Println(y.Numel(), a.Numel(), b.Numel(), dx.Numel())
	// Output: 24 8 6 32
}

func ExampleQLoRAScratch() {
	cpu, _ := backend.Get(backend.CPU)
	var scratch nn.QLoRAScratch
	first, _ := nn.NewQLoRA(tensor.Ones(tensor.F32, tensor.Shape{4, 4}), 8, 2, 4, 42)
	second, _ := nn.NewQLoRA(tensor.Zeros(tensor.F32, tensor.Shape{4, 4}), 8, 2, 4, 43)
	a, _ := nn.NewQLoRAWorkspace(cpu, first, 8, &scratch)
	b, _ := nn.NewQLoRAWorkspace(cpu, second, 8, &scratch)
	h, _ := a.Forward(tensor.Ones(tensor.F32, tensor.Shape{8, 4}))
	y, _ := b.Forward(h)
	_, _, dh, _ := b.Backward(nil, true)
	da, db, _, _ := a.Backward(dh, false)
	fmt.Println(y.Numel(), da.Numel(), db.Numel())
	// Output: 32 8 8
}

func TestQLoRAWorkspace(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, dim := range []int{23, 256} {
			t.Run(fmt.Sprintf("%v-%d", name, dim), func(t *testing.T) {
				const rows = 16
				matrix := func(h, w, seed int) *tensor.Tensor {
					x := tensor.New(tensor.F32, tensor.Shape{h, w})
					for i := range x.Storage().F32() {
						x.Storage().F32()[i] = float32((i*seed)%127-63) / 2048
					}
					return x
				}
				var scratch nn.QLoRAScratch
				var ws [2]*nn.QLoRAWorkspace
				var layers [2]*nn.QLoRALinear
				var params []*tensor.Tensor
				for i, block := range []int{17, 64} {
					q, err := nn.NewQLoRA(matrix(dim, dim, 7+i), block, 8, 7.3, 42)
					if err != nil {
						t.Fatal(err)
					}
					q.B = matrix(8, dim, 17+i)
					layers[i] = q
					params = append(params, q.A, q.B)
					ws[i], err = nn.NewQLoRAWorkspace(be, q, rows, &scratch)
					if err != nil {
						t.Fatal(err)
					}
				}
				x := matrix(rows, dim, 3)
				for step := range 4 {
					layers[0].B.Storage().F32()[0] += 0.125
					layers[1].Alpha += 1
					tape := autograd.NewTapeOn(be)
					want, got := x, x
					check := func(a, b *tensor.Tensor) {
						t.Helper()
						if a == nil || b == nil || !a.Shape().Equal(b.Shape()) {
							t.Fatal("missing or mismatched tensor")
						}
						for i, v := range a.Storage().F32() {
							if math.Float32bits(v) != math.Float32bits(b.Storage().F32()[i]) {
								t.Fatalf("step %d index %d got %g want %g", step, i, v, b.Storage().F32()[i])
							}
						}
					}
					for i, q := range layers {
						var err error
						want, err = q.Forward(tape.Context(), want)
						if err != nil {
							t.Fatal(err)
						}
						got, err = ws[i].Forward(got)
						if err != nil {
							t.Fatal(err)
						}
						check(got, want)
					}
					var dy *tensor.Tensor
					if step >= 2 {
						dy, _ = matrix(dim, rows, 11).Transpose(0, 1)
					}
					all := params
					if step%2 == 1 {
						all = append(params, x)
					}
					var err error
					if dy == nil {
						err = tape.BackwardOnce(want, all)
					} else {
						err = tape.BackwardOnceGrad(want, dy, all)
					}
					if err != nil {
						t.Fatal(err)
					}
					for i := 1; i >= 0; i-- {
						a, b, dx, err := ws[i].Backward(dy, i == 1 || step%2 == 1)
						if err != nil {
							t.Fatal(err)
						}
						check(a, tape.Grad(layers[i].A))
						check(b, tape.Grad(layers[i].B))
						dy = dx
					}
					if step%2 == 1 {
						check(dy, tape.Grad(x))
					} else if dy != nil {
						t.Fatal("unexpected dX")
					}
				}
			})
		}
	}
}

func TestQLoRAScratchGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	var s nn.QLoRAScratch
	var wg sync.WaitGroup
	for i := range 4 {
		q, _ := nn.NewQLoRA(tensor.Full(tensor.F32, tensor.Shape{8, 5}, float64(i+1)), 3, 2, 1, 42)
		w, err := nn.NewQLoRAWorkspace(cpu, q, 2, &s)
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			for range 8 {
				if _, err := w.Forward(tensor.Ones(tensor.F32, tensor.Shape{2, 8})); err != nil {
					t.Error(err)
					return
				}
				_, _, dx, err := w.Backward(nil, true)
				if err != nil || dx.AtF64(0, 0) != float64(5*(i+1)) {
					t.Errorf("wrong base for layer %d: %v", i, err)
					return
				}
			}
		})
	}
	wg.Wait()
	q, _ := nn.NewQLoRA(tensor.Ones(tensor.F32, tensor.Shape{5, 8}), 3, 2, 1, 42)
	if _, err := nn.NewQLoRAWorkspace(cpu, q, 2, &s); err == nil {
		t.Fatal("accepted transposed scratch shape")
	}
	if _, err := nn.NewQLoRAWorkspace(cpu, &nn.QLoRALinear{}, 2, nil); err == nil {
		t.Fatal("accepted invalid layer")
	}
	w, _ := nn.NewQLoRAWorkspace(cpu, q, 2, nil)
	if _, _, _, err := w.Backward(nil, true); err == nil {
		t.Fatal("accepted missing forward")
	}
	q.B = tensor.OnesLike(q.B)
	if _, err := w.Forward(tensor.Ones(tensor.F32, tensor.Shape{2, 5})); err == nil {
		t.Fatal("accepted replaced adapter")
	}
}

func TestNF4CompleteBlocks(t *testing.T) {
	for _, n := range []int{16384, 16448, 65536} {
		packed := make([]byte, n/2)
		scales := make([]float64, n/64)
		for i := range packed {
			packed[i] = byte(i * 31)
		}
		for i := range scales {
			scales[i] = math.Sqrt(float64(i))
		}
		got := nn.DequantizeNF4(packed, scales, 64, n)
		for i, v := range got {
			idx := packed[i/2] >> (4 * (i % 2)) & 15
			want := scales[i/64] * nn.NF4Code(int(idx))
			if math.Float64bits(v) != math.Float64bits(want) {
				t.Fatalf("n=%d index %d got %g want %g", n, i, v, want)
			}
		}
	}
}
