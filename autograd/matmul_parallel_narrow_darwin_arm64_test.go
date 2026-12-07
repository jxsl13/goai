//go:build !goexperiment.simd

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
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestM2ParallelNarrowMatMulGradBits(t *testing.T) {
	cores, _ := syscall.SysctlUint32("hw.perflevel0.logicalcpu")
	if !bf16amx.Available() || cores < 8 {
		t.Skip("requires physical M2 and eight performance cores")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	capability := cpu.(interface {
		CanParallelMatMulGrad(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) bool
	})
	const rows, width, outputs = 512, 256, 4
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			a := tensor.Randn(dtype, 11, tensor.Shape{rows, width})
			b := tensor.Randn(dtype, 21, tensor.Shape{width, outputs})
			g := tensor.Randn(dtype, 31, tensor.Shape{rows, outputs})
			run := func() [2]*tensor.Tensor {
				t.Helper()
				tape := autograd.NewTapeOn(cpu)
				product, err := backend.Execute(tape.Context(), backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
				if err != nil {
					t.Fatal(err)
				}
				if err := tape.BackwardGrad(product[0], g); err != nil {
					t.Fatal(err)
				}
				return [2]*tensor.Tensor{tape.Grad(a), tape.Grad(b)}
			}
			runtime.GOMAXPROCS(4)
			if capability.CanParallelMatMulGrad(ctx, a, b, g) {
				t.Fatal("enabled concurrent products at four workers")
			}
			want := run()
			runtime.GOMAXPROCS(8)
			if !capability.CanParallelMatMulGrad(ctx, a, b, g) {
				t.Fatal("expected concurrent narrow products at eight workers")
			}
			if capability.CanParallelMatMulGrad(ctx.WithOpBackend(backend.OpMatMul, backend.Ref), a, b, g) {
				t.Fatal("accepted explicit MatMul routing")
			}
			smallA := tensor.New(dtype, tensor.Shape{rows, 128})
			smallB := tensor.New(dtype, tensor.Shape{128, outputs})
			if capability.CanParallelMatMulGrad(ctx, smallA, smallB, g) {
				t.Fatal("enabled concurrent products below the work threshold")
			}
			got := run()
			for i, gradient := range got {
				if gradient == nil || want[i] == nil || !gradient.Shape().Equal(want[i].Shape()) {
					t.Fatalf("gradient %d: unexpected shape", i)
				}
				if dtype == tensor.F32 {
					if !slices.EqualFunc(gradient.Storage().F32(), want[i].Storage().F32(), func(x, y float32) bool {
						return math.Float32bits(x) == math.Float32bits(y)
					}) {
						t.Fatalf("Float32 gradient %d differs from sequential products", i)
					}
				} else if !slices.EqualFunc(gradient.Storage().F64(), want[i].Storage().F64(), func(x, y float64) bool {
					return math.Float64bits(x) == math.Float64bits(y)
				}) {
					t.Fatalf("Float64 gradient %d differs from sequential products", i)
				}
			}
		})
	}
}
