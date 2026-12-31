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

func routerDirect(ctx *backend.Context, kind string, x, ids *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	switch kind {
	case "balance":
		return nn.MoEBalanceLossAndGrad(ctx, x, ids, 0.01)
	case "both":
		return nn.MoERouterLossAndGrad(ctx, x, ids, 0.01, 0.001)
	default:
		return nn.ZLossAndGrad(ctx, x, 0.001)
	}
}
func BenchmarkRouterDirect(b *testing.B) { benchRouterTraining(b, routerDirect) }

func ExampleMoERouterLossAndGrad() {
	logits := tensor.New(tensor.F32, tensor.Shape{2, 2})
	ids := tensor.FromFloat32(tensor.Shape{2}, []float32{0, 1})
	loss, grad, err := nn.MoERouterLossAndGrad(nil, logits, ids, 0.01, 0.001)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.5f %.6f\n", loss.AtF64(), grad.AtF64(0, 0))
	// Output: 0.01048 0.000347
}

func TestRouterLossAndGradParity(t *testing.T) {
	ref, _ := backend.Get(backend.Ref)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		round := func(v float64) float64 {
			if dt == tensor.F32 {
				return float64(float32(v))
			}
			return v
		}
		for _, shape := range [][2]int{{1, 1}, {5, 17}, {257, 129}, {4097, 129}} {
			rows, width := shape[0], shape[1]
			x, ids := routerFixture(rows, width, dt)
			if rows == 5 {
				var err error
				x, err = x.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				rows, width = width, rows
				ids = tensor.New(tensor.F64, tensor.Shape{rows})
			} else {
				base := tensor.Full(dt, tensor.Shape{rows, width + 3}, math.NaN())
				view, err := base.Slice(1, 1, width+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range rows {
					for j := range width {
						view.SetF64(x.AtF64(i, j), i, j)
					}
				}
				x = view
			}
			if width > 1 {
				x.SetF64(math.Inf(-1), 0, 0)
				x.SetF64(1000, 1, width-1)
			}
			freq := make([]float64, width)
			for i := range rows {
				freq[int(ids.AtF64(i))]++
			}
			for i := range freq {
				freq[i] /= float64(rows)
			}
			for _, kind := range []string{"z", "balance", "both"} {
				want, _, err := routerTape(backend.NewContext().WithBackend(ref), kind, x, ids)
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
					if rows == 1 {
						ctx = ctx.WithOpBackend(backend.OpZLoss, backend.Ref)
					}
					y, dx, err := routerDirect(ctx, kind, x, ids)
					if err != nil {
						t.Fatal(err)
					}
					if tape.Len() != 0 || dx.Storage() == x.Storage() || dx.Dtype() != dt || !dx.Shape().Equal(x.Shape()) {
						t.Fatal("unexpected graph or gradient storage")
					}
					loss, grad, err := routerTape(ctx, kind, x, ids)
					if err != nil {
						t.Fatal(err)
					}
					for _, v := range []*tensor.Tensor{y, loss} {
						if math.Float64bits(v.AtF64()) != math.Float64bits(want.AtF64()) {
							t.Fatalf("%v %v %v %v got loss %g want %g", name, dt, shape, kind, v.AtF64(), want.AtF64())
						}
					}
					p := make([]float64, width)
					for i := range rows {
						peak := math.Inf(-1)
						for j := range width {
							if v := x.AtF64(i, j); v > peak {
								peak = v
							}
						}
						var sum, dot float64
						for j := range width {
							p[j] = math.Exp(x.AtF64(i, j) - peak)
							sum += p[j]
						}
						for j := range width {
							p[j] /= sum
							dot += freq[j] * p[j]
						}
						zScale := 0.001 * 2 * (peak + math.Log(sum)) / float64(rows)
						scale := 0.01 * float64(width) / float64(rows)
						for j, v := range p {
							expected := round(zScale * v)
							balance := round(scale * v * (freq[j] - dot))
							if kind == "balance" {
								expected = balance
							} else if kind == "both" {
								expected = round(expected + balance)
							}
							for _, g := range []*tensor.Tensor{dx, grad} {
								if math.Float64bits(g.AtF64(i, j)) != math.Float64bits(expected) {
									t.Fatalf("%v %v %v %s [%d,%d] got %g want %g", name, dt, shape, kind, i, j, g.AtF64(i, j), expected)
								}
							}
						}
					}
				}
			}
		}
	}
}

func TestRouterGradientValidation(t *testing.T) {
	x, ids := routerFixture(5, 3, tensor.F32)
	if _, _, err := nn.ZLossAndGrad(nil, x, -1); err == nil {
		t.Fatal("negative z coefficient")
	}
	if _, _, err := nn.MoERouterLossAndGrad(nil, x, nil, 0, 0); err == nil {
		t.Fatal("missing assignments")
	}
	ids.SetF64(3, 2)
	if _, _, err := nn.MoEBalanceLossAndGrad(nil, x, ids, 0); err == nil {
		t.Fatal("out-of-range assignment")
	}
	if _, _, err := nn.MoERouterLossAndGrad(nil, x, ids, 0, 0); err == nil {
		t.Fatal("combined loss accepted invalid assignment")
	}
	ids.SetF64(1, 2)
	tape := autograd.NewTape()
	y, err := nn.MoEBalanceLoss(tape.Context(), x, ids, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.BackwardScaled(y, -2); err != nil {
		t.Fatal(err)
	}
	_, g, err := nn.MoEBalanceLossAndGrad(nil, x, ids, 0)
	if err != nil {
		t.Fatal(err)
	}
	if tape.Grad(ids) != nil {
		t.Fatal("assignments received gradients")
	}
	for i, v := range g.Storage().F32() {
		if tape.Grad(x).Storage().F32()[i] != -2*v {
			t.Fatal("wrong upstream scale")
		}
	}
}
