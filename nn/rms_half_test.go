package nn_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfRMSNorm(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, size := range [][2]int{{1, 1}, {5, 131}, {257, 513}, {256, 1024}} {
			m, d := size[0], size[1]
			t.Run(fmt.Sprintf("%v-%dx%d", dt, m, d), func(t *testing.T) {
				x, err := tensor.Randn(dt, 11, tensor.Shape{d, m}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				u := tensor.Randn(dt, 23, x.Shape())
				layer := &nn.RMSNorm{Gamma: tensor.Randn(dt, 29, tensor.Shape{d}), Eps: 1e-6}
				run := func(be backend.Backend) []*tensor.Tensor {
					tape := autograd.NewTapeOn(be)
					y, err := layer.Forward(tape.Context(), x)
					if err != nil {
						t.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y, u, []*tensor.Tensor{x, layer.Gamma}); err != nil {
						t.Fatal(err)
					}
					return []*tensor.Tensor{y, tape.Grad(x), tape.Grad(layer.Gamma)}
				}
				got, want := run(cpu), run(backend.Reference())
				for i, v := range got {
					if v == nil || v.Dtype() != dt || !v.Shape().Equal(want[i].Shape()) || !slices.Equal(v.Storage().U16()[:v.Numel()], want[i].Storage().U16()[:v.Numel()]) {
						t.Fatalf("output %d differs from FP64 oracle", i)
					}
				}
			})
		}
		for _, alias := range []int{0, 1} {
			in := []*tensor.Tensor{tensor.Randn(dt, 5, tensor.Shape{137}), tensor.Randn(dt, 13, tensor.Shape{137})}
			want, err := backend.Execute(ctx, backend.OpRMSNorm, in, nil)
			if err != nil {
				t.Fatal(err)
			}
			if err = backend.ExecuteInto(ctx, backend.OpRMSNorm, in, []*tensor.Tensor{in[alias]}, nil); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(in[alias].Storage().U16()[:137], want[0].Storage().U16()[:137]) {
				t.Fatal("overlapping destination")
			}
		}
		x := tensor.Ones(dt, tensor.Shape{8})
		for _, be := range []backend.Backend{cpu, backend.Reference()} {
			if _, err := backend.Execute(ctx.WithBackend(be), backend.OpRMSNorm, []*tensor.Tensor{x, x.Cast(tensor.F32)}, nil); err == nil {
				t.Fatal("mixed gamma")
			}
			if _, err := backend.Execute(ctx.WithBackend(be), backend.OpRMSNormBackward, []*tensor.Tensor{x, x, x.Cast(tensor.F32)}, nil); err == nil {
				t.Fatal("mixed upstream gradient")
			}
		}
	}
}

func BenchmarkHalfRMSNorm(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		fixture := func(shape tensor.Shape, offset int) *tensor.Tensor {
			x := tensor.New(tensor.F32, shape)
			for i := range x.Numel() {
				x.Storage().F32()[i] = float32((73*i+offset)%251-125) / 128
			}
			return x.Cast(dt)
		}
		for _, size := range [][2]int{{32, 128}, {128, 1024}, {512, 4096}} {
			m, d := size[0], size[1]
			x, u, g := fixture(tensor.Shape{m, d}, 0), fixture(tensor.Shape{m, d}, 11), fixture(tensor.Shape{d}, 31)
			for _, mode := range []string{"Cast", "Direct"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", mode, dt, m, d), func(b *testing.B) {
					run := func() {
						a, up, gamma := x, u, g
						if mode == "Cast" {
							a, up, gamma = x.Cast(tensor.F64), u.Cast(tensor.F64), g.Cast(tensor.F64)
						}
						tape := autograd.NewTapeOn(cpu)
						layer := nn.RMSNorm{Gamma: gamma, Eps: 1e-5}
						y, err := layer.Forward(tape.Context(), a)
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnceGrad(y, up, []*tensor.Tensor{a, gamma}); err != nil {
							b.Fatal(err)
						}
						dx, dg := tape.Grad(a), tape.Grad(gamma)
						if mode == "Cast" {
							y.Cast(dt)
							dx.Cast(dt)
							dg.Cast(dt)
						}
					}
					run()
					b.ReportAllocs()
					for b.Loop() {
						run()
					}
				})
			}
		}
	}
}
