package nn_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfRoPETape(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		x, err := tensor.Randn(dt, 11, tensor.Shape{84, 137}).Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		up := tensor.Randn(dt, 29, x.Shape())
		for _, attrs := range []backend.RoPEAttrs{
			{Heads: 3, PosOffset: 123, PosScale: 2},
			{Heads: 3, PosOffset: 99, XPos: true, XPosDownscale: true},
			{Heads: 3, PosOffset: 81, Profile: &backend.RoPEProfile{Channels: 18, Gain: 1.125}},
		} {
			run := func(be backend.Backend) (*tensor.Tensor, *tensor.Tensor) {
				tape := autograd.NewTapeOn(be)
				y, err := backend.Execute(tape.Context(), backend.OpRoPE, []*tensor.Tensor{x}, attrs)
				if err != nil {
					t.Fatal(err)
				}
				if err = tape.BackwardOnceGrad(y[0], up, []*tensor.Tensor{x}); err != nil {
					t.Fatal(err)
				}
				return y[0], tape.Grad(x)
			}
			y, dx := run(cpu)
			ref, grad := run(backend.Reference())
			check := func(got, want *tensor.Tensor) {
				t.Helper()
				if got == nil || got.Dtype() != dt || !got.Shape().Equal(x.Shape()) || !slices.Equal(got.Storage().U16()[:x.Numel()], want.Storage().U16()[:x.Numel()]) {
					t.Fatalf("%v rotation mismatch for %+v", dt, attrs)
				}
			}
			check(y, ref)
			check(dx, grad)
		}
	}
}

func BenchmarkHalfRoPE(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, size := range [][3]int{{32, 4, 64}, {128, 16, 64}, {512, 32, 128}} {
			rows, heads, hd := size[0], size[1], size[2]
			attrs := backend.RoPEAttrs{Heads: heads, PosOffset: 17}
			fixture := func(offset int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{rows, heads * hd})
				for i := range x.Numel() {
					x.Storage().F32()[i] = float32((73*i+offset)%251-125) / 128
				}
				return x.Cast(dt)
			}
			x, u := fixture(0), fixture(11)
			for _, mode := range []string{"Cast", "Direct"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%dx%d", mode, dt, rows, heads, hd), func(b *testing.B) {
					run := func() {
						a, up := x, u
						if mode == "Cast" {
							a, up = x.Cast(tensor.F32), u.Cast(tensor.F32)
						}
						tape := autograd.NewTapeOn(cpu)
						y, err := backend.Execute(tape.Context(), backend.OpRoPE, []*tensor.Tensor{a}, attrs)
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnceGrad(y[0], up, []*tensor.Tensor{a}); err != nil {
							b.Fatal(err)
						}
						dx := tape.Grad(a)
						if mode == "Cast" {
							y[0].Cast(dt)
							dx.Cast(dt)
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
