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

func attentionTapePass(t testing.TB, be backend.Backend, in []*tensor.Tensor, a backend.AttnAttrs) [4]*tensor.Tensor {
	tape := autograd.NewTapeOn(be)
	y, err := backend.Execute(tape.Context(), backend.OpMHA, in[:3], a)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.BackwardOnceGrad(y[0], in[3], in[:3]); err != nil {
		t.Fatal(err)
	}
	return [4]*tensor.Tensor{y[0], tape.Grad(in[0]), tape.Grad(in[1]), tape.Grad(in[2])}
}

func TestHalfMHATape(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, tc := range []struct {
			rows, d int
			attrs   backend.AttnAttrs
		}{
			{34, 7, backend.AttnAttrs{Heads: 6, KVHeads: 2, Batch: 2, ALiBi: true, Window: 9, Causal: true, Scale: 1.2}},
			{128, 64, backend.AttnAttrs{Heads: 8, KVHeads: 2, Causal: true}},
			{128, 32, backend.AttnAttrs{Heads: 4, KVHeads: 1, Causal: true}},
			{256, 32, backend.AttnAttrs{Heads: 4, KVHeads: 2, Causal: true}},
			{256, 32, backend.AttnAttrs{Heads: 2, KVHeads: 1}},
			{256, 32, backend.AttnAttrs{Heads: 2, KVHeads: 2, Causal: true}},
		} {
			a := tc.attrs
			t.Run(fmt.Sprintf("%v-%dx%dx%d", dt, tc.rows, a.Heads, a.KVHeads), func(t *testing.T) {
				var in []*tensor.Tensor
				for i, heads := range []int{a.Heads, a.KVHeads, a.KVHeads, a.Heads} {
					x, err := tensor.Randn(dt, uint64(23+i), tensor.Shape{heads * tc.d, tc.rows}).Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
					in = append(in, x)
				}
				want := attentionTapePass(t, backend.Reference(), in, a)
				for range 2 {
					got := attentionTapePass(t, cpu, in, a)
					for i, v := range got {
						if v == nil || v.Dtype() != dt || !v.Shape().Equal(want[i].Shape()) || !slices.Equal(v.Storage().U16()[:v.Numel()], want[i].Storage().U16()[:v.Numel()]) {
							t.Fatalf("output %d differs from FP64 oracle", i)
						}
					}
				}
			})
		}
		x := tensor.Ones(dt, tensor.Shape{4, 8})
		bad := tensor.Ones(dt, tensor.Shape{4, 7})
		for _, be := range []backend.Backend{cpu, backend.Reference()} {
			for _, in := range [][]*tensor.Tensor{{x, x, bad, x}, {x, x, x, bad}, {x, x, x, x.Cast(tensor.F32)}, {x, x, x}} {
				if _, err := backend.Execute(backend.NewContext().WithBackend(be), backend.OpMHABackward, in, nil); err == nil {
					t.Fatal("invalid backward operands")
				}
			}
		}
	}
}

func attentionFixture(dt tensor.Dtype, rows, heads, kv, d int) [4]*tensor.Tensor {
	var in [4]*tensor.Tensor
	for i, n := range []int{heads, kv, kv, heads} {
		x := tensor.New(tensor.F32, tensor.Shape{rows, n * d})
		for j := range x.Numel() {
			x.Storage().F32()[j] = float32((73*j+11*i)%251-125) / 128
		}
		in[i] = x.Cast(dt)
	}
	return in
}

func BenchmarkHalfMHA(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, size := range [][4]int{{32, 4, 2, 32}, {128, 8, 2, 64}, {256, 8, 8, 64}, {256, 8, 2, 64}, {512, 8, 2, 64}} {
			rows, heads, kv, d := size[0], size[1], size[2], size[3]
			a := backend.AttnAttrs{Heads: heads, KVHeads: kv, Causal: true}
			in := attentionFixture(dt, rows, heads, kv, d)
			for _, mode := range []string{"Cast", "Cast32", "Direct"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%dx%dx%d", mode, dt, rows, heads, kv, d), func(b *testing.B) {
					run := func() {
						args := in
						if mode != "Direct" {
							for i, v := range args {
								wide := tensor.F64
								if mode == "Cast32" {
									wide = tensor.F32
								}
								args[i] = v.Cast(wide)
							}
						}
						out := attentionTapePass(b, cpu, args[:], a)
						if mode != "Direct" {
							for _, v := range out {
								v.Cast(dt)
							}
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

func BenchmarkGroupedAttention(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, size := range [][4]int{{128, 8, 2, 64}, {256, 8, 8, 64}, {256, 8, 1, 64}, {256, 8, 2, 64}, {256, 8, 4, 64}, {512, 8, 2, 64}, {512, 8, 4, 64}} {
			rows, heads, kv, d := size[0], size[1], size[2], size[3]
			a := backend.AttnAttrs{Heads: heads, KVHeads: kv, Causal: true}
			in := attentionFixture(dt, rows, heads, kv, d)
			b.Run(fmt.Sprintf("Direct-%s-%dx%dx%dx%d", dt, rows, heads, kv, d), func(b *testing.B) {
				attentionTapePass(b, cpu, in[:], a)
				b.ReportAllocs()
				for b.Loop() {
					attentionTapePass(b, cpu, in[:], a)
				}
			})
		}
	}
}
