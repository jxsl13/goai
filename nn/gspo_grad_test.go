package nn_test

import (
	"fmt"
	"github.com/jxsl13/goai/autograd"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkGSPODirect(b *testing.B) {
	benchGSPO(b, func(ctx *backend.Context, x, old, adv *tensor.Tensor, lengths []int) (*tensor.Tensor, *tensor.Tensor, error) {
		return nn.GSPOLossAndGrad(ctx, x, old, adv, lengths)
	})
}

func ExampleGSPOLossAndGrad() {
	x := tensor.Full(tensor.F32, tensor.Shape{3}, -1)
	adv := tensor.Ones(tensor.F32, tensor.Shape{2})
	loss, g, err := nn.GSPOLossAndGrad(nil, x, x, adv, []int{1, 2})
	if err != nil {
		panic(err)
	}
	fmt.Println(loss.AtF64(), g.AtF64(0), g.AtF64(1))
	// Output: -1 -0.5 -0.25
}

func TestGSPOTrainingParity(t *testing.T) {
	ref, _ := backend.Get(backend.Ref)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, lengths := range [][]int{{1}, {1, 2, 7, 9, 13, 16, 31}, {65537, 1, 1, 1, 1, 7, 17, 5, 21}, {1, 3, 7, 32, 8192, 9001, 3, 9, 5000, 3, 8193, 111, 8000, 7, 1, 5, 1}} {
			n := 0
			for _, l := range lengths {
				n += l
			}
			vec := func(size, salt int) *tensor.Tensor {
				x, err := tensor.Full(dt, tensor.Shape{size + 2}, math.NaN()).Slice(0, 1, size+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range size {
					x.SetF64(float64((i*71+salt)%251-512)/256, i)
				}
				return x
			}
			x, old, adv := vec(n, 3), vec(n, 41), vec(len(lengths), 5)
			for i := range lengths {
				adv.SetF64(float64(i%5-2)/2, i)
			}
			if n == 1 {
				old = old.Cast(tensor.F64)
			}
			const eps = 0.07
			want, err := nn.GSPOLoss(backend.NewContext().WithBackend(ref), x, old, adv, lengths, nn.WithGSPOClipEpsilon(eps))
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
				if n == 1 {
					ctx = ctx.WithOpBackend(backend.OpGSPO, name)
				}
				y, grad, err := nn.GSPOLossAndGrad(ctx, x, old, adv, lengths, nn.WithGSPOClipEpsilon(eps))
				if err != nil {
					t.Fatal(err)
				}
				if tape.Len() != 0 || grad.Storage() == x.Storage() || !grad.Shape().Equal(x.Shape()) || grad.Dtype() != dt {
					t.Fatal("detached gradient ownership")
				}
				copied := append([]int(nil), lengths...)
				loss, err := nn.GSPOLoss(ctx, x, old, adv, copied, nn.WithGSPOClipEpsilon(eps))
				if err != nil {
					t.Fatal(err)
				}
				clear(copied)
				for _, v := range []*tensor.Tensor{y, loss} {
					if math.Float64bits(v.AtF64()) != math.Float64bits(want.AtF64()) {
						t.Fatalf("%v %v %v loss %g want %g", name, dt, lengths, v.AtF64(), want.AtF64())
					}
				}
				if err = tape.BackwardScaled(loss, -1.5); err != nil {
					t.Fatal(err)
				}
				if tape.Grad(old) != nil || tape.Grad(adv) != nil {
					t.Fatal("frozen input received a gradient")
				}
				off := 0
				for i, l := range lengths {
					var sum float64
					for j := off; j < off+l; j++ {
						sum += x.AtF64(j) - old.AtF64(j)
					}
					ratio := math.Exp(sum / float64(l))
					a := adv.AtF64(i)
					var ds float64
					if ratio*a <= math.Max(1-eps, math.Min(1+eps, ratio))*a || ratio > 1-eps && ratio < 1+eps {
						ds = a * ratio
					}
					for k, g := range []*tensor.Tensor{grad, tape.Grad(x)} {
						expected := []float64{1, -1.5}[k] / float64(len(lengths)) * -ds / float64(l)
						if dt == tensor.F32 {
							expected = float64(float32(expected))
						}
						for j := off; j < off+l; j++ {
							if math.Float64bits(g.AtF64(j)) != math.Float64bits(expected) {
								t.Fatalf("%v %v gradient %d token %d got %g want %g", name, dt, k, j, g.AtF64(j), expected)
							}
						}
					}
					off += l
				}
			}
		}
	}
}

func TestGSPOInvalidLengths(t *testing.T) {
	x := tensor.Ones(tensor.F32, tensor.Shape{1})
	for _, name := range []backend.Name{backend.Ref, backend.CPU} {
		be, _ := backend.Get(name)
		ctx := backend.NewContext().WithBackend(be)
		for _, lengths := range [][]int{nil, {0}, {-1}, {2}, {math.MaxInt, math.MaxInt, 3}} {
			adv := tensor.Ones(tensor.F32, tensor.Shape{len(lengths)})
			if _, err := nn.GSPOLoss(ctx, x, x, adv, lengths); err == nil {
				t.Fatalf("accepted %v", lengths)
			}
			if _, _, err := nn.GSPOLossAndGrad(ctx, x, x, adv, lengths); err == nil {
				t.Fatalf("detached accepted %v", lengths)
			}
		}
	}
}
