//go:build cgo && goexperiment.simd

package autograd_test

import (
	"runtime"
	"slices"
	"syscall"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestM2ParallelMatMulGradMatchesSequential(t *testing.T) {
	brand, _ := syscall.Sysctl("machdep.cpu.brand_string")
	guest, err := syscall.SysctlUint32("kern.hv_vmm_present")
	if brand != "Apple M2 Pro" || err != nil || guest != 0 {
		t.Skip("requires a physical M2 Pro")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, shape := range []struct {
		name     string
		m, k, n  int
		parallel bool
	}{
		{"projection", 256, 512, 512, true},
		{"feed-forward", 1024, 512, 2048, true},
		{"output", 1024, 512, 4096, true},
		{"long-feed-forward", 2048, 512, 2048, false},
	} {
		t.Run(shape.name, func(t *testing.T) {
			a := bench.RandF32(tensor.Shape{shape.m, shape.k}, 5)
			b := bench.RandF32(tensor.Shape{shape.k, shape.n}, 6)
			g := bench.RandF32(tensor.Shape{shape.m, shape.n}, 7)
			parallel := cpu.(interface {
				CanParallelMatMulGrad(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) bool
			})
			if parallel.CanParallelMatMulGrad(ctx, a, b, g) != shape.parallel {
				t.Fatalf("unexpected scheduling for %d×%d×%d", shape.m, shape.k, shape.n)
			}
			if !shape.parallel {
				return
			}

			tape := autograd.NewTapeOn(cpu)
			product := mustMatMulForParallelGrad(t, tape.Context(), a, b)
			if err := tape.BackwardGrad(product, g); err != nil {
				t.Fatal(err)
			}
			at, _ := a.Transpose(0, 1)
			bt, _ := b.Transpose(0, 1)
			wantA := mustMatMulForParallelGrad(t, ctx, g, bt)
			wantB := mustMatMulForParallelGrad(t, ctx, at, g)
			for _, pair := range [][2]*tensor.Tensor{{tape.Grad(a), wantA}, {tape.Grad(b), wantB}} {
				got, want := pair[0], pair[1]
				if got == nil || !got.Shape().Equal(want.Shape()) || !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
					t.Fatal("concurrent gradient differs from the sequential matmul")
				}
			}
		})
	}
}

func mustMatMulForParallelGrad(t *testing.T, ctx *backend.Context, a, b *tensor.Tensor) *tensor.Tensor {
	t.Helper()
	out, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return out[0]
}
