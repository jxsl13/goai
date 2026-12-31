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

func ExampleGRPOLossAndGrad() {
	x := tensor.Full(tensor.F32, tensor.Shape{4}, -1)
	adv := tensor.Ones(tensor.F32, x.Shape())
	loss, grad, err := nn.GRPOLossAndGrad(nil, x, x, x, adv)
	if err != nil {
		panic(err)
	}
	fmt.Println(loss.AtF64(), grad.AtF64(0))
	// Output: -1 -0.25
}

func ExamplePPOClipLossAndGrad() {
	x := tensor.Full(tensor.F32, tensor.Shape{2}, -1)
	adv := tensor.Ones(tensor.F32, x.Shape())
	loss, grad, err := nn.PPOClipLossAndGrad(nil, x, x, adv, 0.2)
	if err != nil {
		panic(err)
	}
	fmt.Println(loss.AtF64(), grad.AtF64(0))
	// Output: -1 -0.5
}

func TestPolicyClipParity(t *testing.T) {
	check := func(got, want float64) {
		t.Helper()
		if math.Float64bits(got) != math.Float64bits(want) && !(math.IsNaN(got) && math.IsNaN(want)) {
			t.Fatalf("got %g want %g", got, want)
		}
	}
	ref, _ := backend.Get(backend.Ref)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, n := range []int{1, 7, 257, 4099, 65537} {
			vector := func(period, shift int) *tensor.Tensor {
				x, err := tensor.Full(dt, tensor.Shape{n + 2}, math.NaN()).Slice(0, 1, n+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n {
					x.SetF64(float64(i*71%period+shift)/256, i)
				}
				return x
			}
			x, old, r, adv := vector(251, -512), vector(227, -506), vector(239, -509), vector(197, -98)
			if n > 1 {
				x.SetF64(-1000, 0)
				old.SetF64(-1000, 0)
				r.SetF64(-1000, 0)
				adv.SetF64(1, 0)
				x.SetF64(-1000, 1)
				r.SetF64(-1000, 1)
			}
			for _, beta := range []float64{0, 0.037} {
				const eps = 0.15
				opts := []nn.GRPOOption{nn.WithKLBeta(beta), nn.WithClipEpsilon(eps)}
				ctx := backend.NewContext().WithBackend(ref)
				var want *tensor.Tensor
				var err error
				if beta == 0 {
					want, err = nn.PPOClipLoss(ctx, x, old, adv, eps)
				} else {
					want, err = nn.GRPOLoss(ctx, x, old, r, adv, opts...)
				}
				if err != nil {
					t.Fatal(err)
				}
				for _, name := range []backend.Name{backend.CPU, backend.BLAS, backend.Ref} {
					be, ok := backend.Get(name)
					if !ok {
						continue
					}
					tape := autograd.NewTapeOn(be)
					ctx := tape.Context()
					if n == 7 {
						ctx = ctx.WithOpBackend(backend.OpGRPO, name)
					}
					loss, grad, err := nn.GRPOLossAndGrad(ctx, x, old, r, adv, opts...)
					if err != nil {
						t.Fatal(err)
					}
					if tape.Len() != 0 || grad.Dtype() != dt || !grad.Shape().Equal(x.Shape()) || grad.Storage() == x.Storage() {
						t.Fatal("detached gradient ownership")
					}
					check(loss.AtF64(), want.AtF64())
					if beta == 0 {
						p, pg, err := nn.PPOClipLossAndGrad(ctx, x, old, adv, eps)
						if err != nil {
							t.Fatal(err)
						}
						check(p.AtF64(), want.AtF64())
						for i := range n {
							check(pg.AtF64(i), grad.AtF64(i))
						}
					}
					y, err := nn.GRPOLoss(ctx, x, old, r, adv, opts...)
					if err != nil {
						t.Fatal(err)
					}
					check(y.AtF64(), want.AtF64())
					if err = tape.BackwardGrad(y, tensor.Full(dt, tensor.Shape{}, -1.5)); err != nil {
						t.Fatal(err)
					}
					if tape.Grad(old) != nil || tape.Grad(r) != nil || tape.Grad(adv) != nil {
						t.Fatal("rollout gradients must be nil")
					}
					for i := range n {
						ratio := math.Exp(x.AtF64(i) - old.AtF64(i))
						a := adv.AtF64(i)
						clip := math.Max(1-eps, math.Min(1+eps, ratio))
						var ds float64
						if ratio*a <= clip*a || ratio > 1-eps && ratio < 1+eps {
							ds = a * ratio
						}
						expected := func(seed float64) float64 {
							v := -seed / float64(n) * ds
							if beta != 0 {
								v = seed / float64(n) * (-ds + beta*(1-math.Exp(r.AtF64(i)-x.AtF64(i))))
							}
							if dt == tensor.F32 {
								return float64(float32(v))
							}
							return v
						}
						check(grad.AtF64(i), expected(1))
						check(tape.Grad(x).AtF64(i), expected(-1.5))
					}
				}
			}
		}
	}
}

func TestGRPOZeroBetaIgnoresReference(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	x := tensor.Full(tensor.F32, tensor.Shape{3}, -1)
	old := x.Contiguous().Cast(tensor.F64)
	ref := tensor.Full(tensor.F32, x.Shape(), math.NaN())
	adv := tensor.Ones(tensor.F32, x.Shape())
	tape := autograd.NewTapeOn(cpu)
	ctx := tape.Context().WithOpBackend(backend.OpPPOClip, backend.CPU)
	y, err := nn.GRPOLoss(ctx, x, old, ref, adv, nn.WithKLBeta(0))
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.Backward(y); err != nil {
		t.Fatal(err)
	}
	if y.AtF64() != -1 || tape.Grad(x).AtF64(0) != float64(float32(-1.0/3)) || tape.Grad(ref) != nil {
		t.Fatal("disabled KL changed loss or gradient")
	}
	if _, err = nn.GRPOLoss(ctx, x, old, tensor.Ones(tensor.F32, tensor.Shape{4}), adv, nn.WithKLBeta(0)); err == nil {
		t.Fatal("accepted wrong reference shape")
	}
	if _, _, err = nn.GRPOLossAndGrad(ctx, x, old, ref, tensor.Ones(tensor.F32, tensor.Shape{2})); err == nil {
		t.Fatal("accepted wrong advantage shape")
	}
}
