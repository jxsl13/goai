package nn_test

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleTokenLossAndGrad() {
	logits := tensor.New(tensor.F32, tensor.Shape{2, 4})
	old := tensor.Full(tensor.F32, tensor.Shape{2}, -math.Log(4))
	adv := tensor.Ones(tensor.F32, old.Shape())
	loss, dx, err := nn.TokenLossAndGrad(nil, logits, []int{1, 2}, func(ctx *backend.Context, scores *tensor.Tensor) (*tensor.Tensor, error) {
		return nn.PPOClipLoss(ctx, scores, old, adv, 0.2)
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.2f %.3f\n", loss.AtF64(), dx.AtF64(0, 1))
	// Output: -1.00 -0.375
}

func TestTokenLossAndGrad(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS, backend.Ref} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, width := range []int{1, 7, 513, 32768} {
				const rows = 8
				x, err := tensor.Full(dt, tensor.Shape{rows, width + 3}, math.NaN()).Slice(1, 1, width+1)
				if err != nil {
					t.Fatal(err)
				}
				ids := make([]int, rows)
				adv := tensor.New(dt, tensor.Shape{rows})
				old := tensor.Full(dt, adv.Shape(), -math.Log(float64(width)))
				for i := range rows {
					ids[i] = (i*73 + 1) % width
					adv.SetF64(float64(i-4)/8, i)
					for j := range width {
						x.SetF64(float64((i*73+j)%113)/37, i, j)
					}
				}
				for _, routed := range []bool{false, true} {
					tape := autograd.NewTapeOn(be)
					ctx := tape.Context()
					if routed {
						ctx = ctx.WithOpBackend(backend.OpExp, backend.CPU)
					}
					copied := append([]int(nil), ids...)
					calls := 0
					y, dx, err := nn.TokenLossAndGrad(ctx, x, copied, func(c *backend.Context, s *tensor.Tensor) (*tensor.Tensor, error) {
						calls++
						clear(copied)
						return nn.GRPOLoss(c, s, old, old, adv)
					})
					if err != nil {
						t.Fatal(err)
					}
					if calls != 1 || tape.Len() != 0 || dx.Storage() == x.Storage() || dx.Dtype() != dt || !dx.Shape().Equal(x.Shape()) {
						t.Fatal("unexpected callback, tape or gradient ownership")
					}
					lp, err := nn.TokenLogProbs(ctx, x, ids)
					if err != nil {
						t.Fatal(err)
					}
					want, err := nn.GRPOLoss(ctx, lp, old, old, adv)
					if err != nil {
						t.Fatal(err)
					}
					if err = tape.BackwardOnce(want, []*tensor.Tensor{x}); err != nil {
						t.Fatal(err)
					}
					if math.Float64bits(y.AtF64()) != math.Float64bits(want.AtF64()) {
						t.Fatalf("%v %v width=%d loss %g want %g", name, dt, width, y.AtF64(), want.AtF64())
					}
					g := tape.Grad(x)
					for i := range rows {
						for j := range width {
							if math.Float64bits(dx.AtF64(i, j)) != math.Float64bits(g.AtF64(i, j)) {
								t.Fatalf("%v %v width=%d [%d,%d] got %g want %g", name, dt, width, i, j, dx.AtF64(i, j), g.AtF64(i, j))
							}
						}
					}
				}
			}
		}
	}
}

func TestTokenDirectErrors(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{2, 4})
	ids := []int{1, 2}
	for _, cot := range []*tensor.Tensor{nil, x, tensor.New(tensor.F64, tensor.Shape{2})} {
		if _, _, err := nn.TokenLogProbsAndGrad(nil, x, ids, cot); err == nil {
			t.Fatal("invalid cotangent")
		}
	}
	sentinel := errors.New("objective failed")
	fail := func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error) { return nil, sentinel }
	if _, _, err := nn.TokenLossAndGrad(nil, x, []int{1, 4}, fail); err == nil || errors.Is(err, sentinel) {
		t.Fatal("invalid target reached objective")
	}
	if _, _, err := nn.TokenLossAndGrad(nil, x, ids, fail); !errors.Is(err, sentinel) {
		t.Fatal(err)
	}
	for _, value := range []*tensor.Tensor{x, nil, tensor.New(tensor.F32, tensor.Shape{})} {
		if _, _, err := nn.TokenLossAndGrad(nil, x, ids, func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error) { return value, nil }); err == nil {
			t.Fatal("invalid or disconnected objective")
		}
	}
}
