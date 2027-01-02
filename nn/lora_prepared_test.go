package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type preparedAdapter interface {
	Prepare(*tensor.Tensor) (*nn.LoRABatch, error)
	Forward(*tensor.Tensor) (*tensor.Tensor, error)
	ForwardPrepared(*nn.LoRABatch) (*tensor.Tensor, error)
	Backward(*tensor.Tensor, bool) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error)
}

func ExampleLoRABatch() {
	cpu, _ := backend.Get(backend.CPU)
	l, _ := nn.NewLoRA(tensor.Ones(tensor.F32, tensor.Shape{4, 3}), 2, 4, 42)
	w, _ := nn.NewLoRAWorkspace(cpu, l, 8)
	batch, err := w.Prepare(tensor.Ones(tensor.F32, tensor.Shape{8, 4}))
	if err != nil {
		panic(err)
	}
	opt := nn.NewAdamWF32(l.Params(), 0.001, 0.01)
	for range 2 {
		y, err := w.ForwardPrepared(batch)
		if err != nil {
			panic(err)
		}
		da, db, _, err := w.Backward(y, false)
		if err != nil {
			panic(err)
		}
		if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor {
			if p == l.A {
				return da
			}
			return db
		}); err != nil {
			panic(err)
		}
		fmt.Println(da.Numel(), db.Numel())
	}
	// Output:
	// 8 6
	// 8 6
}

func TestPreparedAdapter(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, kind := range []string{"dense", "nf4"} {
			t.Run(fmt.Sprintf("%v-%s", name, kind), func(t *testing.T) {
				const rows, in, out, r = 17, 67, 53, 7
				weight := tensor.Randn(tensor.F32, 5, tensor.Shape{in, out})
				var ws, other preparedAdapter
				var forward func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error)
				var a, b *tensor.Tensor
				var alpha *float64
				var err error
				if kind == "nf4" {
					q, e := nn.NewQLoRA(weight, 17, r, 7.3, 9)
					if e != nil {
						t.Fatal(e)
					}
					scratch := new(nn.QLoRAScratch)
					ws, err = nn.NewQLoRAWorkspace(be, q, rows, scratch)
					second, _ := nn.NewQLoRA(tensor.ZerosLike(weight), 64, r, 1, 1)
					other, _ = nn.NewQLoRAWorkspace(be, second, rows, scratch)
					a, b, alpha, forward = q.A, q.B, &q.Alpha, q.Forward
				} else {
					l, e := nn.NewLoRA(weight, r, 7.3, 9)
					if e != nil {
						t.Fatal(e)
					}
					ws, err = nn.NewLoRAWorkspace(be, l, rows)
					other, _ = nn.NewLoRAWorkspace(be, l, rows)
					a, b, alpha, forward = l.A, l.B, &l.Alpha, l.Forward
				}
				if err != nil {
					t.Fatal(err)
				}
				var batches [2]*nn.LoRABatch
				var xs [2]*tensor.Tensor
				for i := range batches {
					x, _ := tensor.Randn(tensor.F32, uint64(i+1), tensor.Shape{in, rows}).Transpose(0, 1)
					xs[i] = x.Cast(tensor.F32)
					batches[i], err = ws.Prepare(x)
					if err != nil {
						t.Fatal(err)
					}
					clear(x.Storage().F32())
				}
				if _, err = other.ForwardPrepared(batches[0]); err == nil {
					t.Fatal("accepted foreign batch")
				}
				params := []*tensor.Tensor{a, b}
				opt := nn.NewAdamWF32(params, 0.001, 0.01)
				for step := range 6 {
					idx := step % 2
					x := xs[idx]
					*alpha = []float64{7.3, -1, 0}[step%3]
					tape := autograd.NewTapeOn(be)
					want, err := forward(tape.Context(), x)
					if err != nil {
						t.Fatal(err)
					}
					y, err := ws.ForwardPrepared(batches[idx])
					if err != nil {
						t.Fatal(err)
					}
					if _, err = other.Forward(xs[0]); err != nil {
						t.Fatal(err)
					}
					var dy, seed *tensor.Tensor
					switch step % 3 {
					case 0:
						dy, seed = y, want
					case 1:
						dy, _ = tensor.Randn(tensor.F32, 31, tensor.Shape{out, rows}).Transpose(0, 1)
						seed = dy
					default:
						seed = tensor.OnesLike(y)
					}
					needInput := step%2 == 1
					requested := params
					if needInput {
						requested = append(requested, x)
					}
					if err = tape.BackwardOnceGrad(want, seed, requested); err != nil {
						t.Fatal(err)
					}
					da, db, dx, err := ws.Backward(dy, needInput)
					if err != nil {
						t.Fatal(err)
					}
					expected := []*tensor.Tensor{want, tape.Grad(a), tape.Grad(b), tape.Grad(x)}
					for j, got := range []*tensor.Tensor{y, da, db, dx} {
						ref := expected[j]
						if got == nil && ref == nil {
							continue
						}
						if got == nil || ref == nil || !got.Shape().Equal(ref.Shape()) {
							t.Fatalf("step %d output %d layout", step, j)
						}
						for k, v := range got.Storage().F32()[:got.Numel()] {
							if math.Float32bits(v) != math.Float32bits(ref.Storage().F32()[k]) {
								t.Fatalf("step %d output %d index %d", step, j, k)
							}
						}
					}
					if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor {
						if p == a {
							return da
						}
						return db
					}); err != nil {
						t.Fatal(err)
					}
					clear(y.Storage().F32())
				}
				if _, err = ws.ForwardPrepared(batches[0]); err != nil {
					t.Fatal(err)
				}
				if _, err = ws.ForwardPrepared(nil); err == nil {
					t.Fatal("accepted nil batch")
				}
				if _, _, _, err = ws.Backward(nil, false); err == nil {
					t.Fatal("retained stale pass")
				}
			})
		}
	}
}

func BenchmarkPreparedAdapter(b *testing.B) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, size := range [][3]int{{16, 1024, 8}, {64, 512, 16}} {
			m, d, r := size[0], size[1], size[2]
			matrix := func(h, w, seed int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{h, w})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i*seed%127-63) / 2048
				}
				return x
			}
			for _, kind := range []string{"dense", "nf4"} {
				for _, mode := range []string{"Fresh", "Prepare", "Reuse"} {
					b.Run(fmt.Sprintf("%v/%s/%s-%dx%dx%d", name, mode, kind, m, d, r), func(b *testing.B) {
						x, weight := matrix(m, d, 1), matrix(d, d, 1)
						a, bb := matrix(d, r, 3), matrix(r, d, 5)
						var ws preparedAdapter
						var err error
						if kind == "dense" {
							l, _ := nn.NewLoRA(weight, r, float64(2*r), 42)
							l.A, l.B = a, bb
							ws, err = nn.NewLoRAWorkspace(be, l, m)
						} else {
							q, _ := nn.NewQLoRA(weight, 64, r, float64(2*r), 42)
							q.A, q.B = a, bb
							ws, err = nn.NewQLoRAWorkspace(be, q, m, nil)
						}
						if err != nil {
							b.Fatal(err)
						}
						opt := nn.NewAdamWF32([]*tensor.Tensor{a, bb}, 0.001, 0.01)
						batch, err := ws.Prepare(x)
						if err != nil {
							b.Fatal(err)
						}
						step := func() {
							var y *tensor.Tensor
							switch mode {
							case "Prepare":
								if _, err = ws.Prepare(x); err != nil {
									b.Fatal(err)
								}
								return
							case "Fresh":
								y, err = ws.Forward(x)
							case "Reuse":
								y, err = ws.ForwardPrepared(batch)
							}
							if err != nil {
								b.Fatal(err)
							}
							da, db, _, err := ws.Backward(y, false)
							if err != nil {
								b.Fatal(err)
							}
							if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor {
								if p == a {
									return da
								}
								return db
							}); err != nil {
								b.Fatal(err)
							}
						}
						step()
						b.ReportAllocs()
						for b.Loop() {
							step()
						}
					})
				}
			}
		}
	}
}

func TestPreparedAdapterGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	l, err := nn.NewLoRA(tensor.Ones(tensor.F32, tensor.Shape{8, 8}), 2, 4, 42)
	if err != nil {
		t.Fatal(err)
	}
	x := tensor.OnesLike(l.W)
	w, err := nn.NewLoRAWorkspace(cpu, l, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = w.Prepare(nil); err == nil {
		t.Fatal("nil snapshot")
	}
	batch, err := w.Prepare(x)
	if err != nil {
		t.Fatal(err)
	}
	y, err := w.ForwardPrepared(batch)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = w.Prepare(y); err == nil {
		t.Fatal("borrowed output as input")
	}
	if _, _, _, err = w.Backward(nil, true); err == nil {
		t.Fatal("failed preparation left a pending backward")
	}
	l.A = tensor.WrapFloat32(l.A.Shape(), l.W.Storage().F32()[:l.A.Numel()])
	if _, err = w.ForwardPrepared(batch); err == nil {
		t.Fatal("changed adapter")
	}
	w, err = nn.NewLoRAWorkspace(cpu, l, 8)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = w.Prepare(x); err == nil {
		t.Fatal("adapter overlapping frozen weight")
	}
}
