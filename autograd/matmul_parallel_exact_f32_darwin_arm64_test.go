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
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestM2ParallelExactFloat32MatMulGrad(t *testing.T) {
	cores, _ := syscall.SysctlUint32("hw.perflevel0.logicalcpu")
	if !bf16amx.Available() || cores < 8 {
		t.Skip("requires physical M2 AMX and eight performance cores")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	const m, k, n = 256, 512, 512
	at := bench.RandF32(tensor.Shape{k, m}, 51)
	b := bench.RandF32(tensor.Shape{k, n}, 52)
	g := bench.RandF32(tensor.Shape{m, n}, 53)
	a, err := at.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	parallel := cpu.(interface {
		CanParallelMatMulGrad(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) bool
	})
	run := func() [2]*tensor.Tensor {
		t.Helper()
		tape := autograd.NewTapeOn(cpu)
		out, err := backend.Execute(tape.Context(), backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.BackwardGrad(out[0], g); err != nil {
			t.Fatal(err)
		}
		return [2]*tensor.Tensor{tape.Grad(a), tape.Grad(b)}
	}
	if parallel.CanParallelMatMulGrad(ctx, a, b, g) {
		t.Fatal("enabled concurrent products with four workers")
	}
	want := run()
	runtime.GOMAXPROCS(8)
	if !parallel.CanParallelMatMulGrad(ctx, a, b, g) {
		t.Fatal("expected concurrent products with eight workers")
	}
	const short = m - 16
	shortA, err := a.Slice(0, 0, short)
	if err != nil {
		t.Fatal(err)
	}
	shortG, err := g.Slice(0, 0, short)
	if err != nil {
		t.Fatal(err)
	}
	if parallel.CanParallelMatMulGrad(ctx, shortA, b, shortG) {
		t.Fatal("accepted a weight gradient with a partial AMX column tile")
	}
	got := run()
	for i, gradient := range got {
		if gradient == nil || want[i] == nil || !gradient.Shape().Equal(want[i].Shape()) ||
			!slices.EqualFunc(gradient.Storage().F32(), want[i].Storage().F32(), func(x, y float32) bool {
				return math.Float32bits(x) == math.Float32bits(y)
			}) {
			t.Fatalf("gradient %d differs from sequential products", i)
		}
	}
}
