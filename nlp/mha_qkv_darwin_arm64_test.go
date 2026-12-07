//go:build !goexperiment.simd

package nlp_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

type separateMHAProducts struct{ backend.Backend }

func TestMHAAMXSharedQKVMatchesSeparateProducts(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires physical M2 AMX")
	}
	cpu, _ := backend.Get(backend.CPU)
	fused := cpu.(interface {
		QKVMatMul(*backend.Context, *tensor.Tensor, [3]*tensor.Tensor) ([3]*tensor.Tensor, bool)
	})
	const rows, width, heads = 128, 128, 4
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			random := func(shape tensor.Shape, seed uint64) *tensor.Tensor {
				return bench.RandF64(shape, seed).Cast(dtype)
			}
			x := random(tensor.Shape{rows, width}, 11)
			wq := random(tensor.Shape{width, width}, 21)
			wk, err := random(tensor.Shape{width, width}, 31).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			wv := random(tensor.Shape{width, width}, 41)
			wo := random(tensor.Shape{width, width}, 51)
			weights := [3]*tensor.Tensor{wq, wk, wv}
			ctx := backend.NewContext().WithBackend(cpu)
			if _, used := fused.QKVMatMul(ctx, x, weights); !used {
				t.Fatal("expected M2 AMX projection")
			}
			if _, used := fused.QKVMatMul(ctx.WithOpBackend(backend.OpMatMul, backend.Ref), x, weights); used {
				t.Fatal("used the shared projection despite explicit MatMul routing")
			}
			bad := tensor.New(dtype, tensor.Shape{width, width})
			bad.SetF64(math.NaN(), 0, 0)
			if _, used := fused.QKVMatMul(ctx, x, [3]*tensor.Tensor{wq, wk, bad}); used {
				t.Fatal("expected a NaN in the last projection to use the ordinary kernels")
			}
			m, err := nlp.NewMHA(heads, wq, wk, wv, wo)
			if err != nil {
				t.Fatal(err)
			}
			m.Causal = true
			m.Bias = map[string]*tensor.Tensor{
				"q": random(tensor.Shape{width}, 61),
				"k": random(tensor.Shape{width}, 71),
				"v": random(tensor.Shape{width}, 81),
			}

			run := func(be backend.Backend) (*tensor.Tensor, *autograd.Tape) {
				t.Helper()
				tape := autograd.NewTapeOn(be)
				y, err := m.ForwardBatched(tape.Context(), x, 2)
				if err != nil {
					t.Fatal(err)
				}
				if err := tape.Backward(y); err != nil {
					t.Fatal(err)
				}
				return y, tape
			}
			want, sequential := run(separateMHAProducts{cpu})
			got, shared := run(cpu)
			if shared.Len() != sequential.Len() {
				t.Fatalf("shared tape recorded %d operators, want %d", shared.Len(), sequential.Len())
			}
			check := func(got, want *tensor.Tensor) {
				t.Helper()
				if got == nil || want == nil || !got.Shape().Equal(want.Shape()) {
					t.Fatalf("tensor shape mismatch: got %v, want %v", got, want)
				}
				got, want = got.Contiguous(), want.Contiguous()
				if dtype == tensor.F32 {
					if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool {
						return math.Float32bits(a) == math.Float32bits(b)
					}) {
						t.Fatal("Float32 tensor differs from separate products")
					}
				} else if !slices.EqualFunc(got.Storage().F64(), want.Storage().F64(), func(a, b float64) bool {
					return math.Float64bits(a) == math.Float64bits(b)
				}) {
					t.Fatal("Float64 tensor differs from separate products")
				}
			}
			check(got, want)
			for _, param := range []*tensor.Tensor{x, wq, wk, wv, wo, m.Bias["q"], m.Bias["k"], m.Bias["v"]} {
				check(shared.Grad(param), sequential.Grad(param))
			}
		})
	}
}
