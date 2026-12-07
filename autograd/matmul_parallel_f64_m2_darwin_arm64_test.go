package autograd_test

import (
	"math"
	"runtime"
	"slices"
	"syscall"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestM2ParallelFloat64MatMulGradMatchesSequential(t *testing.T) {
	cores, _ := syscall.SysctlUint32("hw.perflevel0.logicalcpu")
	if !bf16amx.Available() || cores < 8 {
		t.Skip("requires physical M2 AMX and eight performance cores")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	cpu, _ := backend.Get(backend.CPU)
	base := backend.NewContext().WithBackend(cpu)
	const m, k, n = 256, 512, 512
	a := bench.RandF64(tensor.Shape{m, k}, 51)
	b := bench.RandF64(tensor.Shape{k, n}, 52)
	g := bench.RandF64(tensor.Shape{m, n}, 53)
	at, err := a.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	bt, err := b.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	matmul := func(ctx *backend.Context, left, right *tensor.Tensor) *tensor.Tensor {
		t.Helper()
		out, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{left, right}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out[0]
	}
	wantA, wantB := matmul(base, g, bt), matmul(base, at, g)

	provider := cpu.(interface {
		GPTAttentionScopeF64(*backend.Context, int, int) (backend.Backend, func())
	})
	scoped, close := provider.GPTAttentionScopeF64(base, m, 64<<20)
	if scoped == nil {
		t.Fatal("expected a float64 attention scope")
	}
	defer close()

	for _, tc := range []struct {
		name string
		be   backend.Backend
	}{{"standard", cpu}, {"attention scope", scoped}} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := base.WithBackend(tc.be)
			parallel := tc.be.(interface {
				CanParallelMatMulGrad(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) bool
			})
			if !parallel.CanParallelMatMulGrad(ctx, a, b, g) {
				t.Fatal("expected concurrent AMX products")
			}
			routed := ctx.WithOpBackend(backend.OpMatMul, backend.Ref)
			if parallel.CanParallelMatMulGrad(routed, a, b, g) {
				t.Fatal("accepted a routed matmul")
			}
			bad, err := g.Slice(1, 0, n-1)
			if err != nil {
				t.Fatal(err)
			}
			if parallel.CanParallelMatMulGrad(ctx, a, b, bad) {
				t.Fatal("accepted a mismatched cotangent")
			}

			tape := autograd.NewTapeOn(tc.be)
			recording := tape.Context()
			if parallel.CanParallelMatMulGrad(recording, a, b, g) {
				t.Fatal("accepted a recording context")
			}
			product := matmul(recording, a, b)
			if err := tape.BackwardGrad(product, g); err != nil {
				t.Fatal(err)
			}
			for _, pair := range [][2]*tensor.Tensor{{tape.Grad(a), wantA}, {tape.Grad(b), wantB}} {
				got, want := pair[0], pair[1]
				if got == nil || !got.Shape().Equal(want.Shape()) ||
					!slices.EqualFunc(got.Storage().F64(), want.Storage().F64(), func(x, y float64) bool {
						return math.Float64bits(x) == math.Float64bits(y)
					}) {
					t.Fatal("concurrent gradient differs from the sequential matmul")
				}
			}
		})
	}
}
