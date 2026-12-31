package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestPairTrainingParity(t *testing.T) {
	ref, _ := backend.Get(backend.Ref)
	beta, gamma, alpha, lambda := 0.31, 0.23, 0.27, 0.37
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, n := range []int{1, 127, 129, 513, 4111} {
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
			w, l, rw, rl := vector(251, -384), vector(227, -397), vector(239, -413), vector(197, -400)
			if n == 513 {
				l = l.Cast(tensor.F64)
				rl = rl.Cast(tensor.F32)
			}
			if n > 1 {
				w.SetF64(-5000, 0)
				l.SetF64(-5000, 1)
			}
			for _, tc := range []struct {
				op    backend.Op
				attrs backend.Attrs
				in    []*tensor.Tensor
			}{
				{backend.OpDPO, backend.DPOAttrs{Beta: beta}, []*tensor.Tensor{w, l, rw, rl}},
				{backend.OpIPO, backend.IPOAttrs{Beta: beta}, []*tensor.Tensor{w, l, rw, rl}},
				{backend.OpCPO, backend.CPOAttrs{Beta: beta, Alpha: alpha}, []*tensor.Tensor{w, l}},
				{backend.OpSimPO, backend.SimPOAttrs{Beta: beta, Gamma: gamma}, []*tensor.Tensor{w, l}},
				{backend.OpORPO, backend.ORPOAttrs{Lambda: lambda}, []*tensor.Tensor{w, l}},
			} {
				want, err := backend.Execute(backend.NewContext().WithBackend(ref), tc.op, tc.in, tc.attrs)
				if err != nil {
					t.Fatal(err)
				}
				for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
					be, ok := backend.Get(name)
					if !ok {
						continue
					}
					tape := autograd.NewTapeOn(be)
					out, err := backend.Execute(tape.Context(), tc.op, tc.in, tc.attrs)
					if err != nil {
						t.Fatal(err)
					}
					if math.Float64bits(out[0].AtF64()) != math.Float64bits(want[0].AtF64()) {
						t.Fatalf("%v %v %d %v loss %g want %g", name, dt, n, tc.op, out[0].AtF64(), want[0].AtF64())
					}
					seed := -1.5
					if err = tape.BackwardScaled(out[0], seed); err != nil {
						t.Fatal(err)
					}
					if tape.Grad(rw) != nil || tape.Grad(rl) != nil {
						t.Fatal("reference gradients must be nil")
					}
					for i := range n {
						a, b := w.AtF64(i), l.AtF64(i)
						scale := seed / float64(n)
						var dw, dl float64
						switch tc.op {
						case backend.OpDPO:
							z := beta * ((a - rw.AtF64(i)) - (b - rl.AtF64(i)))
							s := 1 / (1 + math.Exp(z))
							if z > 0 {
								e := math.Exp(-z)
								s = e / (1 + e)
							}
							dl = seed * beta / float64(n) * s
							dw = -dl
						case backend.OpIPO:
							dw = seed * 2 / float64(n) * (((a - rw.AtF64(i)) - (b - rl.AtF64(i))) - 1/(2*beta))
							dl = -dw
						case backend.OpCPO:
							s := 1 / (1 + math.Exp(beta*(a-b)))
							dw, dl = scale*(-beta*s-alpha), scale*(beta*s)
						case backend.OpSimPO:
							s := 1 / (1 + math.Exp(beta*(a-b)-gamma))
							dw, dl = scale*(-beta*s), scale*(beta*s)
						case backend.OpORPO:
							pw, pl := math.Exp(a), math.Exp(b)
							s := 1 / (1 + math.Exp((a-b)-(math.Log1p(-pw)-math.Log1p(-pl))))
							dw, dl = scale*(-1-lambda*s/(1-pw)), scale*(lambda*s/(1-pl))
						}
						for k, x := range []*tensor.Tensor{w, l} {
							g := tape.Grad(x)
							if g == nil || g.Dtype() != x.Dtype() || !g.Shape().Equal(x.Shape()) {
								t.Fatal("missing or malformed policy gradient")
							}
							expected := [2]float64{dw, dl}[k]
							if x.Dtype() == tensor.F32 {
								expected = float64(float32(expected))
							}
							if math.Float64bits(g.AtF64(i)) != math.Float64bits(expected) {
								t.Fatalf("%v %v %d %v grad %d[%d] got %g want %g", name, dt, n, tc.op, k, i, g.AtF64(i), expected)
							}
						}
					}
				}
			}
		}
	}
}

func TestSimPOExplicitZeroMargin(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.Ref} {
		be, _ := backend.Get(name)
		tape := autograd.NewTapeOn(be)
		w, l := vec([]float64{-2}), vec([]float64{-2})
		loss, err := nn.SimPO(tape.Context(), w, l, nn.Gamma(0))
		if err != nil {
			t.Fatal(err)
		}
		if err = tape.Backward(loss); err != nil {
			t.Fatal(err)
		}
		if loss.AtF64() != math.Ln2 || tape.Grad(w).AtF64(0) != -1 || tape.Grad(l).AtF64(0) != 1 {
			t.Fatal("zero margin must use the unshifted logistic objective")
		}
		w = vec([]float64{math.Inf(-1)})
		loss, err = nn.SimPO(tape.Context(), w, l, nn.Gamma(0))
		if err != nil || !math.IsInf(loss.AtF64(), 1) {
			t.Fatalf("disabled regularizer corrupted infinite loss: %v", err)
		}
	}
}
