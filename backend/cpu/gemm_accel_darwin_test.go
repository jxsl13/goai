//go:build darwin && cgo && arm64 && goexperiment.simd

package cpu

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestM2NEONCheckpointPreservesExceptionalResults(t *testing.T) {
	if m2ProjectionWorkers < 4 || !m2NEONCheckpointWorkers(runtime.GOMAXPROCS(0)) {
		t.Skip("requires a native M2 Pro with eight to twelve Go workers and at least four native threads")
	}
	const m, k, n = 4, 1024, 2048
	a := tensor.Ones(tensor.F32, tensor.Shape{m, k})
	raw := tensor.Ones(tensor.F32, tensor.Shape{n, k})
	weights, err := raw.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	dst := tensor.New(tensor.F32, tensor.Shape{m, n})
	if !matmulViewsF32(a, weights, dst, m, k, n) {
		t.Fatal("declined a finite checkpoint projection")
	}
	for i, v := range dst.Storage().F32() {
		if v != k {
			t.Fatalf("element %d = %g, want %d", i, v, k)
		}
	}

	ctx := backend.NewContext().WithBackend(std)
	for _, bits := range []uint32{0x7f800000, 0x7fc01555} {
		raw.Storage().F32()[0] = math.Float32frombits(bits)
		if matmulViewsF32(a, weights, dst, m, k, n) {
			t.Fatalf("view kernel accepted nonfinite value %08x", bits)
		}
		want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, weights.Contiguous()}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, weights}, []*tensor.Tensor{dst}, nil); err != nil {
			t.Fatal(err)
		}
		for i, v := range want[0].Storage().F32() {
			got := dst.Storage().F32()[i]
			if math.Float32bits(got) != math.Float32bits(v) {
				t.Fatalf("input %08x, element %d = %08x, want %08x", bits, i, math.Float32bits(got), math.Float32bits(v))
			}
		}
	}
}
