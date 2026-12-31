package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestGLATrainingMatchesComposite(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	checkGLATraining(t, cpu)
	if be, ok := backend.Get(backend.BLAS); ok {
		checkGLATraining(t, be)
	}
}

func checkGLATraining(t *testing.T, be backend.Backend) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, size := range [][3]int{{2, 1, 1}, {5, 3, 2}, {17, 9, 13}, {64, 32, 32}, {257, 17, 29}} {
			l, k, v := size[0], size[1], size[2]
			matrix := func(cols, period int, padded bool) *tensor.Tensor {
				pitch := cols
				if padded {
					pitch += 3
				}
				base := tensor.Full(dt, tensor.Shape{l + 1, pitch}, math.NaN())
				x, err := base.Slice(0, 1, l+1)
				if err != nil {
					t.Fatal(err)
				}
				if padded {
					x, err = x.Slice(1, 1, cols+1)
					if err != nil {
						t.Fatal(err)
					}
				}
				for i := range x.Numel() {
					x.SetF64(math.Sin(float64(i*71%period-period/2)*0.25)/3, i/cols, i%cols)
				}
				return x
			}
			q, key, val, gate := matrix(k, 251, l == 257), matrix(k, 239, true), matrix(v, 233, true), matrix(k, 17, true)
			for i := range gate.Numel() {
				gate.SetF64(float64(i%13+244)/256, i/k, i%k)
			}
			for j := range k {
				gate.SetF64(math.NaN(), 0, j)
			}
			gate.SetF64(0, 1, 0)
			seed := matrix(v, 227, true)
			in := []*tensor.Tensor{q, key, val, gate}
			run := func(composite, once bool) []*tensor.Tensor {
				tape := autograd.NewTapeOn(be)
				ctx := tape.Context()
				if composite {
					ctx = ctx.WithOpBackend(backend.OpMul, backend.CPU)
				}
				y, err := nn.GatedLinearAttention(ctx, q, key, val, gate)
				if err != nil {
					t.Fatal(err)
				}
				if (tape.Len() == 1) == composite {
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
			want := run(true, true)
			for _, once := range []bool{false, true} {
				for j, x := range run(false, once) {
					for i := range x.Numel() {
						r, c := i/x.Shape()[1], i%x.Shape()[1]
						got, ref := x.AtF64(r, c), want[j].AtF64(r, c)
						if dt == tensor.F64 {
							if !fusedParityClose(got, ref) {
								t.Fatalf("%v %v result %d[%d] got %v want %v", dt, size, j, i, got, ref)
							}
						} else if !(math.Abs(got-ref) <= 1e-5*math.Max(1, math.Abs(ref))) {
							t.Fatalf("%v %v result %d[%d] got %v want %v", dt, size, j, i, got, ref)
						}
					}
				}
			}
		}
	}
}

func TestGLARecordingGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	q := tensor.Ones(tensor.F32, tensor.Shape{4, 2})
	gate := tensor.Ones(tensor.F32, q.Shape())
	rec := &opRecorder{}
	if _, err := nn.GatedLinearAttention(backend.NewContext().WithBackend(cpu).WithRecorder(rec), q, q, q, gate); err != nil {
		t.Fatal(err)
	}
	if len(rec.ops) <= 1 {
		t.Fatal("custom recorder lost intermediate operations")
	}
	tape := autograd.NewTapeOn(cpu, autograd.WithAnomalyDetection())
	if _, err := nn.GatedLinearAttention(tape.Context(), q, q, q, gate); err != nil {
		t.Fatal(err)
	}
	if tape.Len() <= 1 {
		t.Fatal("anomaly checks lost intermediate operations")
	}
	single := tensor.Ones(tensor.F32, tensor.Shape{1, 2})
	unused := tensor.Ones(tensor.F32, single.Shape())
	tape = autograd.NewTapeOn(cpu)
	y, err := nn.GatedLinearAttention(tape.Context(), single, single, single, unused)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.Backward(y); err != nil {
		t.Fatal(err)
	}
	if tape.Grad(unused) != nil {
		t.Fatal("first gate must be unused")
	}
}

func TestGLAKernelValidation(t *testing.T) {
	x := tensor.Ones(tensor.F32, tensor.Shape{4, 3})
	v := tensor.Ones(tensor.F32, tensor.Shape{4, 5})
	for _, name := range []backend.Name{backend.Ref, backend.CPU} {
		be, _ := backend.Get(name)
		ctx := backend.NewContext().WithBackend(be)
		for _, in := range [][]*tensor.Tensor{{x, x, v}, {x, x, v, v}, {x, x, x, x.Cast(tensor.F64)}, {x, x, tensor.Ones(tensor.F32, tensor.Shape{3, 5}), x}} {
			if _, err := backend.Execute(ctx, backend.OpGLA, in, nil); err == nil {
				t.Fatal("accepted invalid GLA inputs")
			}
		}
		if _, err := backend.Execute(ctx, backend.OpGLABackward, []*tensor.Tensor{x, x, v, x, x}, nil); err == nil {
			t.Fatal("accepted invalid cotangent")
		}
	}
}
