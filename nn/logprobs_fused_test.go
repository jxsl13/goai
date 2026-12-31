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

func TestTokenLogProbsFusedMatchesComposite(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	checkTokenFusion(t, cpu, 0)
}

func TestPaddedTokenLogProbs(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	checkTokenFusion(t, cpu, 7)
}

func checkTokenFusion(t *testing.T, be backend.Backend, padding int) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, width := range []int{2, 17, 512, 513, 32000} {
			t.Run(fmt.Sprintf("%v/%d", dt, width), func(t *testing.T) {
				const rows = 9
				base := tensor.Full(dt, tensor.Shape{rows + 1, width + padding}, math.NaN())
				logits, err := base.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				if padding > 0 {
					logits, err = logits.Slice(1, 1, width+1)
					if err != nil {
						t.Fatal(err)
					}
				}
				targets := make([]int, rows)
				upstream := tensor.New(dt, tensor.Shape{rows})
				for i := range rows {
					targets[i] = (i*97 + 1) % width
					upstream.SetF64(float64(i-4)/7, i)
					for j := range width {
						v := math.Sin(float64(i*31+j)*0.43) * 11
						switch i {
						case 0:
							v = 1e30 // the log normalizer would disappear if added to the max
						case 1:
							if j == 0 || j == width-1 {
								v = 14
							}
						case 2:
							if j == 0 {
								v = math.Inf(-1)
							}
						case 3:
							if j == 1 {
								v = -2000
							}
						case 4:
							v = math.Copysign(0, float64(j%2)-0.5)
						}
						logits.SetF64(v, i, j)
					}
				}
				run := func(composite bool) (*tensor.Tensor, *tensor.Tensor, int) {
					tape := autograd.NewTapeOn(be)
					ctx := tape.Context()
					if composite {
						ctx = ctx.WithOpBackend(backend.OpExp, backend.CPU)
					}
					ids := append([]int(nil), targets...)
					lp, err := nn.TokenLogProbs(ctx, logits, ids)
					if err != nil {
						t.Fatal(err)
					}
					clear(ids)
					n := tape.Len()
					if err = tape.BackwardOnceGrad(lp, upstream, []*tensor.Tensor{logits}); err != nil {
						t.Fatal(err)
					}
					return lp, tape.Grad(logits), n
				}
				want, dwant, full := run(true)
				direct, ddirect, err := nn.TokenLogProbsAndGrad(backend.NewContext().WithBackend(be), logits, targets, upstream)
				if err != nil {
					t.Fatal(err)
				}
				got, dgot, fused := run(false)
				if full <= 1 || fused != 1 {
					t.Fatalf("node counts %d and %d", full, fused)
				}
				for i := range rows {
					if math.Float64bits(direct.AtF64(i)) != math.Float64bits(want.AtF64(i)) {
						t.Fatalf("direct value %d", i)
					}
					if math.Float64bits(got.AtF64(i)) != math.Float64bits(want.AtF64(i)) {
						t.Fatalf("value %d = %.17g want %.17g", i, got.AtF64(i), want.AtF64(i))
					}
					for j := range width {
						if math.Float64bits(ddirect.AtF64(i, j)) != math.Float64bits(dwant.AtF64(i, j)) {
							t.Fatalf("direct gradient [%d,%d]", i, j)
						}
						if math.Float64bits(dgot.AtF64(i, j)) != math.Float64bits(dwant.AtF64(i, j)) {
							t.Fatalf("gradient [%d,%d] = %.17g want %.17g", i, j, dgot.AtF64(i, j), dwant.AtF64(i, j))
						}
					}
				}
			})
		}
	}
}

func TestTokenLogProbsAnomalyKeepsIntermediateChecks(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	tape := autograd.NewTapeOn(cpu, autograd.WithAnomalyDetection())
	x := tensor.FromFloat64(tensor.Shape{1, 2}, []float64{math.Inf(-1), 42})
	if _, err := nn.TokenLogProbs(tape.Context(), x, []int{1}); err != nil {
		t.Fatal(err)
	}
	if tape.Err() == nil || tape.Len() <= 1 {
		t.Fatal("masked nonfinite intermediate went undetected")
	}
}

func TestTokenLogProbsKernelValidation(t *testing.T) {
	logits := tensor.FromFloat32(tensor.Shape{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	for _, name := range []backend.Name{backend.CPU, backend.Ref} {
		be, ok := backend.Get(name)
		if !ok {
			t.Fatalf("missing backend %v", name)
		}
		ctx := backend.NewContext().WithBackend(be)
		for _, bad := range []float64{-1, 3, 1.5, math.Inf(1), math.NaN()} {
			ids := tensor.FromFloat64(tensor.Shape{2}, []float64{0, bad})
			if _, err := backend.Execute(ctx, backend.OpTokenLogProbs, []*tensor.Tensor{logits, ids}, nil); err == nil {
				t.Fatalf("accepted target %v", bad)
			}
			if _, err := backend.Execute(ctx, backend.OpTokenLogProbsBackward, []*tensor.Tensor{logits, ids, tensor.Ones(tensor.F32, tensor.Shape{2})}, nil); err == nil {
				t.Fatalf("accepted target %v in backward", bad)
			}
		}
		ids := tensor.FromFloat64(tensor.Shape{2}, []float64{1, 2})
		for _, bad := range []*tensor.Tensor{tensor.Ones(tensor.F64, tensor.Shape{2}), tensor.Ones(tensor.F32, tensor.Shape{2, 1})} {
			if _, err := backend.Execute(ctx, backend.OpTokenLogProbsBackward, []*tensor.Tensor{logits, ids, bad}, nil); err == nil {
				t.Fatal("invalid cotangent accepted")
			}
		}
	}
}

func TestTokenLogProbsStridedAndReference(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ref := backend.Reference()
	x := tensor.FromFloat64(tensor.Shape{4, 2}, []float64{1, 2, -3, 4, 0, 9, 5, 8})
	view, err := x.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	targets := []int{2, 3}
	ids := tensor.FromFloat64(tensor.Shape{2}, []float64{2, 3})
	cot := tensor.FromFloat64(tensor.Shape{2}, []float64{1.25, -0.75})
	tape := autograd.NewTapeOn(cpu)
	want, err := nn.TokenLogProbs(tape.Context(), view, targets)
	if err != nil {
		t.Fatal(err)
	}
	if tape.Len() <= 1 {
		t.Fatal("strided input must use the composite path")
	}
	if err = tape.BackwardGrad(want, cot); err != nil {
		t.Fatal(err)
	}
	for _, be := range []backend.Backend{cpu, ref} {
		fused := autograd.NewTapeOn(be)
		got, err := backend.Execute(fused.Context(), backend.OpTokenLogProbs, []*tensor.Tensor{view, ids}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err = fused.BackwardGrad(got[0], cot); err != nil {
			t.Fatal(err)
		}
		if fused.Grad(ids) != nil {
			t.Fatal("targets must be detached")
		}
		for i := range 2 {
			if got[0].AtF64(i) != want.AtF64(i) {
				t.Fatalf("%v row %d differs", be.Name(), i)
			}
			for j := range 4 {
				if fused.Grad(view).AtF64(i, j) != tape.Grad(view).AtF64(i, j) {
					t.Fatalf("%v gradient [%d,%d] differs", be.Name(), i, j)
				}
			}
		}
	}
}
