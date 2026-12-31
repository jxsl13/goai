package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleLinearCrossEntropy() {
	h := tensor.Ones(tensor.F32, tensor.Shape{3, 2})
	w := tensor.Zeros(tensor.F32, tensor.Shape{2, 4})
	labels := tensor.FromFloat32(tensor.Shape{3}, []float32{-100, -100, 2})
	loss, err := nn.LinearCrossEntropy(backend.NewContext(), h, w, labels, nn.WithIgnoreIndex(-100))
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.4f\n", loss.AtF64())
	// Output: 1.3863
}

func ExampleTiedCrossEntropy() {
	h := tensor.Ones(tensor.F32, tensor.Shape{2, 3})
	table := tensor.Zeros(tensor.F32, tensor.Shape{4, 3})
	labels := tensor.FromFloat32(tensor.Shape{2}, []float32{-100, 1})
	tape := autograd.NewTape()
	loss, err := nn.TiedCrossEntropy(tape.Context(), h, table, labels, nn.WithIgnoreIndex(-100))
	if err != nil {
		panic(err)
	}
	if err = tape.Backward(loss); err != nil {
		panic(err)
	}
	fmt.Println(tape.Grad(table).Shape())
	// Output: (4, 3)
}

func TestProjectedLoss(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, tied := range []bool{false, true} {
			for _, red := range []backend.Reduction{backend.ReductionMean, backend.ReductionSum, backend.ReductionNone} {
				for _, mask := range []string{"none", "all", "suffix", "scattered", "single"} {
					t.Run(fmt.Sprintf("%v/tied=%t/%v/%s", dt, tied, red, mask), func(t *testing.T) {
						checkProjectedLoss(t, dt, tied, red, mask)
					})
				}
			}
		}
	}
}

func checkProjectedLoss(t *testing.T, dt tensor.Dtype, tied bool, red backend.Reduction, mask string) {
	const n, d, v = 17, 11, 37
	makeMatrix := func(rows, cols int) *tensor.Tensor {
		m := tensor.New(dt, tensor.Shape{rows, cols + 2})
		for i := range m.Numel() {
			m.SetF64(float64(i%47-23)/32, i/(cols+2), i%(cols+2))
		}
		view, err := m.Slice(1, 1, cols+1)
		if err != nil {
			t.Fatal(err)
		}
		return view
	}
	x := makeMatrix(n, d)
	rows, cols := d, v
	if tied {
		rows, cols = v, d
	}
	w := makeMatrix(rows, cols)
	labels := tensor.New(tensor.F64, tensor.Shape{n + 1})
	target, err := labels.Slice(0, 1, n+1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		id := (i*17 + 2) % v
		if mask == "all" || mask == "suffix" && i < 12 || mask == "scattered" && i%3 != 0 || mask == "single" && i != 9 {
			id = -100
		}
		target.SetF64(float64(id), i)
	}
	opts := []nn.CEOption{nn.WithIgnoreIndex(-100), nn.WithReduction(red), nn.WithLabelSmoothing(0.13), nn.WithZLoss(0.01)}
	be, _ := backend.Get(backend.CPU)
	run := func(dense bool) []*tensor.Tensor {
		tape := autograd.NewTapeOn(be)
		ctx := tape.Context()
		var loss *tensor.Tensor
		var err error
		if dense {
			var logits *tensor.Tensor
			if tied {
				logits, err = nn.TiedProjection(ctx, x, w)
			} else {
				out, e := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x, w}, nil)
				if e != nil {
					t.Fatal(e)
				}
				logits = out[0]
			}
			if err != nil {
				t.Fatal(err)
			}
			loss, err = nn.CrossEntropy(ctx, logits, target, opts...)
		} else if tied {
			loss, err = nn.TiedCrossEntropy(ctx, x, w, target, opts...)
		} else {
			loss, err = nn.LinearCrossEntropy(ctx, x, w, target, opts...)
		}
		if err != nil {
			t.Fatal(err)
		}
		seed := tensor.Full(dt, loss.Shape(), -0.75)
		if red == backend.ReductionNone {
			for j := range n {
				seed.SetF64(float64(j-4)/8, j)
			}
		}
		if err = tape.BackwardOnceGrad(loss, seed, []*tensor.Tensor{x, w, target}); err != nil {
			t.Fatal(err)
		}
		if tape.Grad(target) != nil {
			t.Fatal("labels received gradients")
		}
		return []*tensor.Tensor{loss, tape.Grad(x), tape.Grad(w)}
	}
	want, got := run(true), run(false)
	for k, a := range want {
		b := got[k]
		if a == nil || b == nil || !a.Shape().Equal(b.Shape()) {
			t.Fatalf("missing or misshaped tensor %d", k)
		}
		for i := range a.Numel() {
			idx := tensor.Unravel(i, a.Shape())
			ref, value := a.AtF64(idx...), b.AtF64(idx...)
			// ADR-0021 allows a tolerance on native FP32 matrix products.
			// Compacting changes GEMM dimensions. Still require exact masked
			// zeros and keep this fixture well inside the native error budget.
			if dt == tensor.F32 && cpu.F32NativeKernelsEnabled() && ref != 0 &&
				math.Abs(value-ref) <= 1e-6+1e-5*math.Abs(ref) {
				continue
			}
			if math.Float64bits(ref) != math.Float64bits(value) && !(math.IsNaN(ref) && math.IsNaN(value)) {
				t.Fatalf("tensor %d at %v got %.17g want %.17g", k, idx, value, ref)
			}
		}
	}
}

func TestProjectedLossValidation(t *testing.T) {
	h := tensor.Ones(tensor.F32, tensor.Shape{2, 3})
	w := tensor.Ones(tensor.F32, tensor.Shape{3, 4})
	for _, targets := range []*tensor.Tensor{nil, tensor.Ones(tensor.F32, tensor.Shape{1}), tensor.FromFloat32(tensor.Shape{2}, []float32{-100, 4})} {
		if _, err := nn.LinearCrossEntropy(nil, h, w, targets, nn.WithIgnoreIndex(-100)); err == nil {
			t.Fatal("invalid targets accepted")
		}
	}
	all := tensor.Full(tensor.F32, tensor.Shape{2}, -100)
	if _, err := nn.LinearCrossEntropy(nil, h, w, all, nn.WithIgnoreIndex(-100), nn.WithLabelSmoothing(1)); err == nil {
		t.Fatal("ignored batch bypassed validation")
	}
}

func TestProjectedLossAnomaly(t *testing.T) {
	h := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{math.Inf(1), 2})
	w := tensor.Ones(tensor.F64, tensor.Shape{1, 3})
	labels := tensor.FromFloat64(tensor.Shape{2}, []float64{-100, 1})
	tape := autograd.NewTape(autograd.WithAnomalyDetection())
	if _, err := nn.LinearCrossEntropy(tape.Context(), h, w, labels, nn.WithIgnoreIndex(-100)); err != nil {
		t.Fatal(err)
	}
	if tape.Err() == nil {
		t.Fatal("skipped the nonfinite projection during anomaly checking")
	}
}
