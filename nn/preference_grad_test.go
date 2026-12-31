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

func ExampleDPOAndGrads() {
	w, l := vec([]float64{-2}), vec([]float64{-3})
	loss, chosen, rejected, err := nn.DPOAndGrads(nil, w, l, w, l)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.4f %.2f %.2f\n", loss.AtF64(), chosen.AtF64(0), rejected.AtF64(0))
	// Output: 0.6931 -0.05 0.05
}

func ExampleKTOAndGrad() {
	x := vec([]float64{-1, -2})
	loss, g, err := nn.KTOAndGrad(nil, x, x, vec([]float64{1, 0}))
	if err != nil {
		panic(err)
	}
	fmt.Println(loss.AtF64(), g.AtF64(0), g.AtF64(1))
	// Output: 0.5 -0.0125 0.0125
}

func TestPreferenceDirectParity(t *testing.T) {
	ref, _ := backend.Get(backend.Ref)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, n := range []int{1, 129, 513, 8193} {
			vector := func(period, shift int) *tensor.Tensor {
				x, err := tensor.Full(dt, tensor.Shape{n + 2}, math.NaN()).Slice(0, 1, n+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n {
					x.SetF64(float64(i*71%period+shift)/117, i)
				}
				return x
			}
			w, l, rw, rl, labels := vector(251, -384), vector(227, -397), vector(239, -413), vector(197, -400), vector(3, -1)
			if n == 513 {
				l = l.Cast(tensor.F64)
				rw = rw.Cast(tensor.F64)
			}
			if n > 1 {
				w.SetF64(-5000, 0)
				l.SetF64(-5000, 1)
			}
			opts := []nn.PrefOption{nn.Beta(0.31), nn.Gamma(0.23), nn.CPOAlpha(0.27), nn.Lambda(0.37), nn.DesirableWeight(0.85), nn.UndesirableWeight(1.13), nn.ReferencePoint(0.17)}
			for _, name := range []backend.Name{backend.CPU, backend.BLAS, backend.Ref} {
				be, ok := backend.Get(name)
				if !ok {
					continue
				}
				for _, op := range []backend.Op{backend.OpDPO, backend.OpIPO, backend.OpCPO, backend.OpSimPO, backend.OpORPO, backend.OpKTO} {
					tape := autograd.NewTapeOn(be)
					ctx := tape.Context()
					if n == 1 {
						ctx = ctx.WithOpBackend(op, backend.Ref)
					}
					var y, dw, dl, want *tensor.Tensor
					var err error
					switch op {
					case backend.OpDPO:
						y, dw, dl, err = nn.DPOAndGrads(ctx, w, l, rw, rl, opts...)
					case backend.OpIPO:
						y, dw, dl, err = nn.IPOAndGrads(ctx, w, l, rw, rl, opts...)
					case backend.OpCPO:
						y, dw, dl, err = nn.CPOAndGrads(ctx, w, l, opts...)
					case backend.OpSimPO:
						y, dw, dl, err = nn.SimPOAndGrads(ctx, w, l, opts...)
					case backend.OpORPO:
						y, dw, dl, err = nn.ORPOAndGrads(ctx, w, l, opts...)
					case backend.OpKTO:
						y, dw, err = nn.KTOAndGrad(ctx, w, rw, labels, opts...)
					}
					if err != nil {
						t.Fatal(err)
					}
					if tape.Len() != 0 || dw.Storage() == w.Storage() || dl != nil && dl.Storage() == l.Storage() {
						t.Fatal("detached result recorded or aliased input")
					}
					switch op {
					case backend.OpDPO:
						want, err = nn.DPO(ctx, w, l, rw, rl, opts...)
					case backend.OpIPO:
						want, err = nn.IPO(ctx, w, l, rw, rl, opts...)
					case backend.OpCPO:
						want, err = nn.CPO(ctx, w, l, opts...)
					case backend.OpSimPO:
						want, err = nn.SimPO(ctx, w, l, opts...)
					case backend.OpORPO:
						want, err = nn.ORPO(ctx, w, l, opts...)
					case backend.OpKTO:
						want, err = nn.KTO(ctx, w, rw, labels, opts...)
					}
					if err != nil {
						t.Fatal(err)
					}
					if err = tape.Backward(want); err != nil {
						t.Fatal(err)
					}
					if tape.Grad(rw) != nil || tape.Grad(rl) != nil || tape.Grad(labels) != nil {
						t.Fatal("frozen operands received gradients")
					}
					if op == backend.OpKTO {
						want, err = nn.KTO(backend.NewContext().WithBackend(ref), w, rw, labels, opts...)
						if err != nil {
							t.Fatal(err)
						}
					}
					for j, v := range []*tensor.Tensor{y, dw, dl} {
						expected := []*tensor.Tensor{want, tape.Grad(w), tape.Grad(l)}[j]
						if op == backend.OpKTO && j == 2 {
							continue
						}
						if v == nil || expected == nil || v.Dtype() != expected.Dtype() || !v.Shape().Equal(expected.Shape()) {
							t.Fatal("result metadata")
						}
						for i := range v.Numel() {
							var a, b float64
							if j == 0 {
								a, b = v.AtF64(), expected.AtF64()
							} else {
								a, b = v.AtF64(i), expected.AtF64(i)
							}
							if math.Float64bits(a) != math.Float64bits(b) {
								t.Fatalf("%v %v %v n=%d result=%d[%d] got %g want %g", op, name, dt, n, j, i, a, b)
							}
						}
					}
				}
			}
		}
	}
}

func TestPreferenceDirectAliasedInputs(t *testing.T) {
	x := vec([]float64{-2})
	for _, name := range []backend.Name{backend.Ref, backend.CPU} {
		be, _ := backend.Get(name)
		ctx := backend.NewContext().WithBackend(be)
		loss, dw, dl, err := nn.SimPOAndGrads(ctx, x, x, nn.Gamma(0))
		if err != nil || loss.AtF64() != math.Ln2 || dw.AtF64(0) != -1 || dl.AtF64(0) != 1 {
			t.Fatalf("shared input partial derivatives: %v", err)
		}
		if _, _, _, err = nn.DPOAndGrads(ctx, x, nil, x, x); err == nil {
			t.Fatal("nil input")
		}
		if _, _, err = nn.KTOAndGrad(ctx, x, x, vec([]float64{0, 1})); err == nil {
			t.Fatal("mismatched labels")
		}
	}
}

func TestKTOScaledGradient(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		const n = 8201
		x, r, labels := tensor.New(dt, tensor.Shape{n}), tensor.New(dt, tensor.Shape{n}), tensor.New(dt, tensor.Shape{n})
		for i := range n {
			x.SetF64(float64(i*71%239-374)/127, i)
			r.SetF64(float64(i*71%227-317)/123, i)
			labels.SetF64(float64(i%3-1), i)
		}
		x.SetF64(-5000, 0)
		r.SetF64(-5000, 1)
		beta, z, des, undes, seed := 0.31, 0.17, 0.85, 1.13, -1.5
		tape := autograd.NewTapeOn(cpu)
		loss, err := nn.KTO(tape.Context(), x, r, labels, nn.Beta(beta), nn.ReferencePoint(z), nn.DesirableWeight(des), nn.UndesirableWeight(undes))
		if err != nil {
			t.Fatal(err)
		}
		if err = tape.BackwardScaled(loss, seed); err != nil {
			t.Fatal(err)
		}
		if tape.Grad(r) != nil || tape.Grad(labels) != nil {
			t.Fatal("reference and labels must stay frozen")
		}
		for i := range n {
			reward := beta * (x.AtF64(i) - r.AtF64(i))
			margin, weight := reward-z, undes
			if labels.AtF64(i) != 0 {
				margin, weight = z-reward, -des
			}
			s := 1 / (1 + math.Exp(-margin))
			if margin < 0 {
				e := math.Exp(margin)
				s = e / (1 + e)
			}
			want := seed * beta / n * weight * s * (1 - s)
			if dt == tensor.F32 {
				want = float64(float32(want))
			}
			if got := tape.Grad(x).AtF64(i); math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("%v [%d] got %g want %g", dt, i, got, want)
			}
		}
	}
}
