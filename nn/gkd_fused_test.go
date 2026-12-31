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

func TestGKDFused(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	checkGKDFusion(t, cpu)
}

func checkGKDFusion(t *testing.T, be backend.Backend) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, width := range []int{1, 17, 1023, 1024, 1025, 8193} {
			for _, beta := range []float64{0, 0.17, 0.5, 0.95, 1} {
				t.Run(fmt.Sprintf("%v/%d/%g", dt, width, beta), func(t *testing.T) {
					shape := tensor.Shape{2, 3, width}
					s, p := tensor.New(dt, shape), tensor.New(dt, shape)
					for i := range s.Numel() {
						s.SetF64(7*math.Sin(float64(i)*1.25), i/(3*width), i/width%3, i%width)
						p.SetF64(4*math.Cos(float64(i)*0.3), i/(3*width), i/width%3, i%width)
					}
					g := tensor.Full(dt, tensor.Shape{}, -1.37)
					run := func(composite, once bool) []*tensor.Tensor {
						tape := autograd.NewTapeOn(be)
						ctx := tape.Context()
						if composite {
							ctx = ctx.WithOpBackend(backend.OpLog, backend.CPU)
						}
						loss, err := nn.GKDLoss(ctx, s, p, beta)
						if err != nil {
							t.Fatal(err)
						}
						if (tape.Len() == 3) == composite {
							t.Fatalf("unexpected tape length %d", tape.Len())
						}
						if once {
							err = tape.BackwardOnceGrad(loss, g, []*tensor.Tensor{s})
						} else {
							err = tape.BackwardGrad(loss, g)
						}
						if err != nil {
							t.Fatal(err)
						}
						if once {
							if tape.Grad(p) != nil {
								t.Fatal("retained frozen gradient")
							}
							return []*tensor.Tensor{loss, tape.Grad(s)}
						}
						return []*tensor.Tensor{loss, tape.Grad(s), tape.Grad(p)}
					}
					want := run(true, false)
					for _, once := range []bool{false, true} {
						for j, x := range run(false, once) {
							for i := range x.Numel() {
								var idx []int
								if j != 0 {
									idx = []int{i / (3 * width), i / width % 3, i % width}
								}
								a, b := x.AtF64(idx...), want[j].AtF64(idx...)
								if math.Float64bits(a) != math.Float64bits(b) {
									t.Fatalf("item %d at %d got %.17g want %.17g", j, i, a, b)
								}
							}
						}
					}
				})
			}
		}
	}
}

func TestGKDSharedAncestor(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	x := tensor.FromFloat32(tensor.Shape{2, 3}, []float32{-2, -1, 0, 1, 2, 3})
	run := func(composite bool) []float32 {
		tape := autograd.NewTapeOn(cpu)
		ctx := tape.Context()
		if composite {
			ctx = ctx.WithOpBackend(backend.OpLog, backend.CPU)
		}
		teacher, err := backend.Execute(ctx, backend.OpNeg, []*tensor.Tensor{x}, nil)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := nn.GKDLoss(ctx, x, teacher[0], 0.35)
		if err != nil {
			t.Fatal(err)
		}
		if err = tape.BackwardOnce(loss, []*tensor.Tensor{x}); err != nil {
			t.Fatal(err)
		}
		return tape.Grad(x).Storage().F32()
	}
	want, got := run(true), run(false)
	for i, v := range want {
		if got[i] != v {
			t.Fatalf("shared gradient %d = %g want %g", i, got[i], v)
		}
	}
}

func TestGKDAnomalyAndUnderflow(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		x := tensor.New(dt, tensor.Shape{2})
		x.SetF64(-2000, 0)
		y := tensor.Ones(dt, x.Shape())
		ctx := backend.NewContext().WithBackend(cpu)
		probabilities, err := backend.Execute(ctx, backend.OpSoftmax, []*tensor.Tensor{x}, nil)
		if err != nil {
			t.Fatal(err)
		}
		// The native FP32 SIMD build clamps the exponent. The default
		// build and FP64 underflow exactly to zero.
		zero := probabilities[0].AtF64(0) == 0
		if dt == tensor.F64 && !zero {
			t.Fatal("expected softmax underflow")
		}
		tape := autograd.NewTapeOn(cpu, autograd.WithAnomalyDetection())
		if _, err := nn.GKDLoss(tape.Context(), x, y, 0.5); err != nil {
			t.Fatal(err)
		}
		if tape.Len() <= 3 || (tape.Err() != nil) != zero {
			t.Fatalf("anomaly mismatch for %v, zero %t, err %v", dt, zero, tape.Err())
		}
		for _, beta := range []float64{0, 0.5, 1} {
			got, err := nn.GKDLoss(ctx, x, y, beta)
			if err != nil {
				t.Fatal(err)
			}
			want, err := nn.GKDLoss(ctx.WithOpBackend(backend.OpLog, backend.CPU), x, y, beta)
			if err != nil {
				t.Fatal(err)
			}
			a, b := got.AtF64(), want.AtF64()
			if a != b && !(math.IsNaN(a) && math.IsNaN(b)) {
				t.Fatalf("beta %g got %g want %g", beta, a, b)
			}
			if zero && ((beta == 0 && !math.IsInf(a, 1)) || (beta != 0 && !math.IsNaN(a))) {
				t.Fatalf("beta %g loss %g", beta, a)
			}
		}
	}
}

func TestGKDOrderedReduction(t *testing.T) {
	if testing.Short() {
		t.Skip("multiple term buffers")
	}
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	shape := tensor.Shape{129, 8193}
	x, y := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
	for i := range x.Numel() {
		x.Storage().F32()[i] = float32(i%101) / 19
		y.Storage().F32()[i] = float32(i%29) / 17
	}
	got, err := nn.GKDLoss(ctx, x, y, 0.35)
	if err != nil {
		t.Fatal(err)
	}
	want, err := nn.GKDLoss(ctx.WithOpBackend(backend.OpLog, backend.CPU), x, y, 0.35)
	if err != nil {
		t.Fatal(err)
	}
	if got.AtF64() != want.AtF64() {
		t.Fatalf("got %g want %g", got.AtF64(), want.AtF64())
	}
}

func TestGKDPrimitiveValidation(t *testing.T) {
	p := tensor.Ones(tensor.F32, tensor.Shape{2, 3})
	for _, name := range []backend.Name{backend.Ref, backend.CPU} {
		b, _ := backend.Get(name)
		ctx := backend.NewContext().WithBackend(b)
		if _, err := backend.Execute(ctx, backend.OpGKD, []*tensor.Tensor{p, p}, backend.GKDAttrs{StudentOnly: true}); err == nil {
			t.Fatal("forward accepted backward-only attributes")
		}
		for _, tc := range []struct {
			op     backend.Op
			inputs []*tensor.Tensor
			beta   float64
		}{
			{backend.OpGKD, []*tensor.Tensor{p}, 0},
			{backend.OpGKD, []*tensor.Tensor{p, p}, -1},
			{backend.OpGKD, []*tensor.Tensor{p, tensor.Ones(tensor.F64, p.Shape())}, 0},
			{backend.OpGKDBackward, []*tensor.Tensor{p, p, p}, 0},
		} {
			if _, err := backend.Execute(ctx, tc.op, tc.inputs, backend.GKDAttrs{Beta: tc.beta}); err == nil {
				t.Fatalf("%v %v accepted invalid input", name, tc.op)
			}
		}
	}
}
