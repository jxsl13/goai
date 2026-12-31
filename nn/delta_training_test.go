package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestDeltaTrainingMatchesComposite(t *testing.T) {
	_, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, size := range [][3]int{{2, 1, 1}, {5, 3, 2}, {17, 9, 13}, {69, 32, 17}, {129, 17, 29}} {
			l, k, v := size[0], size[1], size[2]
			matrix := func(cols, period int) *tensor.Tensor {
				base := tensor.Full(dt, tensor.Shape{l + 1, cols + 3}, math.NaN())
				x, err := base.Slice(0, 1, l+1)
				if err != nil {
					t.Fatal(err)
				}
				x, err = x.Slice(1, 1, cols+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range x.Numel() {
					x.SetF64(math.Sin(float64(i*71%period-period/2)*0.25)/3, i/cols, i%cols)
				}
				return x
			}
			q, key, val, alpha, beta := matrix(k, 251), matrix(k, 239), matrix(v, 233), matrix(1, 17), matrix(1, 19)
			for i := range l {
				alpha.SetF64(float64(i%13+244)/256, i, 0)
				beta.SetF64(float64(i%7)/6, i, 0)
			}
			alpha.SetF64(math.NaN(), 0, 0)
			alpha.SetF64(0, l/2, 0)
			seed := matrix(v, 227)
			for _, gated := range []bool{false, true} {
				in := []*tensor.Tensor{q, key, val, beta}
				if gated {
					in = append(in, alpha)
				}
				run := func(be backend.Backend, composite, once bool) []*tensor.Tensor {
					tape := autograd.NewTapeOn(be)
					ctx := tape.Context()
					if composite {
						ctx = ctx.WithOpBackend(backend.OpMul, backend.CPU)
					}
					var y *tensor.Tensor
					var err error
					if gated {
						y, err = nn.GatedDeltaNet(ctx, q, key, val, alpha, beta)
					} else {
						y, err = nn.DeltaNet(ctx, q, key, val, beta)
					}
					if err != nil {
						t.Fatal(err)
					}
					nodes := 3 // two normalizations and one delta rule
					if k == 1 {
						nodes = 11
					} // width one keeps the same-shape division path
					if (!composite && tape.Len() != nodes) || (composite && tape.Len() <= 11) {
						t.Fatalf("unexpected tape length %d", tape.Len())
					}
					if once {
						err = tape.BackwardOnceGrad(y, seed, in)
					} else {
						err = tape.BackwardGrad(y, seed)
					}
					if err != nil {
						t.Fatal(err)
					}
					result := []*tensor.Tensor{y}
					for _, x := range in {
						g := tape.Grad(x)
						if g == nil || !g.Shape().Equal(x.Shape()) || g.Dtype() != dt {
							t.Fatal("invalid gradient")
						}
						result = append(result, g)
					}
					return result
				}
				for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
					be, ok := backend.Get(name)
					if !ok {
						continue
					}
					want := run(be, true, true)
					for _, once := range []bool{false, true} {
						for j, x := range run(be, false, once) {
							for i := range x.Numel() {
								r, c := i/x.Shape()[1], i%x.Shape()[1]
								got, ref := x.AtF64(r, c), want[j].AtF64(r, c)
								tol := 1e-10
								if dt == tensor.F32 {
									tol = 1e-5
								}
								if !(math.Abs(got-ref) <= tol*math.Max(1, math.Abs(ref))) {
									t.Fatalf("%v %v %v gated=%v result %d[%d] got %v want %v", name, dt, size, gated, j, i, got, ref)
								}
							}
						}
					}
				}
			}
		}
	}
}

func TestDeltaRuleGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	q := tensor.Ones(tensor.F32, tensor.Shape{4, 5})
	v := tensor.Ones(tensor.F32, tensor.Shape{4, 7})
	beta := tensor.Ones(tensor.F32, tensor.Shape{4, 1})
	ctx := backend.NewContext().WithBackend(cpu)
	rec := &opRecorder{}
	if _, err := nn.DeltaNet(ctx.WithRecorder(rec), q, q, v, beta); err != nil {
		t.Fatal(err)
	}
	for _, op := range rec.ops {
		if op == backend.OpDeltaRule {
			t.Fatal("custom recorder lost intermediate operations")
		}
	}
	tape := autograd.NewTapeOn(cpu, autograd.WithAnomalyDetection())
	if _, err := nn.GatedDeltaNet(tape.Context(), q, q, v, beta, beta); err != nil {
		t.Fatal(err)
	}
	if tape.Len() <= 11 {
		t.Fatal("anomaly checks lost intermediate operations")
	}
	single := tensor.Ones(tensor.F32, tensor.Shape{1, 5})
	alpha := tensor.Ones(tensor.F32, tensor.Shape{1, 1})
	tape = autograd.NewTapeOn(cpu)
	y, err := nn.GatedDeltaNet(tape.Context(), single, single, single, alpha, tensor.Ones(tensor.F32, alpha.Shape()))
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.Backward(y); err != nil {
		t.Fatal(err)
	}
	if tape.Grad(alpha) != nil {
		t.Fatal("single-step decay must be unused")
	}
	for _, name := range []backend.Name{backend.CPU, backend.Ref} {
		be, _ := backend.Get(name)
		for _, in := range [][]*tensor.Tensor{{q, q, v}, {q, v, v, beta}, {q, q, v, q}, {q, q, v, beta, q}, {q, q, v, beta.Cast(tensor.F64)}} {
			if _, err := backend.Execute(ctx.WithBackend(be), backend.OpDeltaRule, in, nil); err == nil {
				t.Fatal("invalid delta rule input accepted")
			}
		}
		if _, err := backend.Execute(ctx.WithBackend(be), backend.OpDeltaRuleBackward, []*tensor.Tensor{q, q, v, beta, q}, nil); err == nil {
			t.Fatal("invalid cotangent accepted")
		}
	}
}
