//go:build darwin && cgo && arm64 && goexperiment.simd

package cpu

import (
	"math"
	"runtime"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestM2NEONCheckpointPreservesExceptionalResults(t *testing.T) {
	for _, rows := range []int{1, 2, 3, 4, 7, 8, 16, 32} {
		t.Run(strconv.Itoa(rows), func(t *testing.T) {
			testM2NEONCheckpointPreservesExceptionalResults(t, rows)
		})
	}
}

func testM2NEONCheckpointPreservesExceptionalResults(t *testing.T, m int) {
	t.Helper()
	const k, n = 2048, 4096
	if !m2NEONCheckpointWorkers(m, true) {
		t.Skip("requires a native M2 Pro with eight to twelve Go workers and at least eight native threads")
	}
	if m == 32 && (!m2CheckpointAMXPhysical || gemmF32AMX == nil) {
		t.Skip("requires the physical M2 checkpoint AMX path")
	}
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

func TestM2FusedCheckpointMatchesPackedNEON(t *testing.T) {
	for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 8, 16, 32} {
		t.Run(strconv.Itoa(rows), func(t *testing.T) {
			n := 2048
			if rows == 32 {
				n = 4096
			}
			testM2FusedCheckpointMatchesPackedNEON(t, rows, n)
		})
	}
	t.Run("32-midwidth", func(t *testing.T) {
		if runtime.GOMAXPROCS(0) != 8 {
			t.Skip("midwidth AMX uses eight Go workers")
		}
		testM2FusedCheckpointMatchesPackedNEON(t, 32, 2048)
	})
}

func testM2FusedCheckpointMatchesPackedNEON(t *testing.T, m, n int) {
	t.Helper()
	const k = 2048
	if !m2NEONCheckpointWorkers(m, true) {
		t.Skip("requires a native M2 Pro with eight to twelve Go workers and at least eight native threads")
	}
	if m == 32 && (!m2CheckpointAMXPhysical || gemmF32AMX == nil) {
		t.Skip("requires the physical M2 checkpoint AMX path")
	}
	x := tensor.Randn(tensor.F32, 19, tensor.Shape{m, k + 5})
	a, err := x.Slice(1, 2, k+2)
	if err != nil {
		t.Fatal(err)
	}
	raw := tensor.Randn(tensor.F32, 31, tensor.Shape{n + 1, k + 7})
	w, err := raw.Slice(0, 1, n+1)
	if err != nil {
		t.Fatal(err)
	}
	w, err = w.Slice(1, 3, k+3)
	if err != nil {
		t.Fatal(err)
	}
	weights, err := w.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	// The packed reference requires three rows. Add zero rows only for
	// that reference so the public call still projects the original view.
	refRows := max(m, 3)
	refInput := a
	if m < refRows {
		refInput = tensor.New(tensor.F32, tensor.Shape{refRows, k})
		src := a.Storage().F32()[a.Offset():]
		dst := refInput.Storage().F32()
		for i := range m {
			copy(dst[i*k:][:k], src[i*a.Strides()[0]:][:k])
		}
	}
	want := tensor.New(tensor.F32, tensor.Shape{refRows, n})
	if !matmulBatchedTransposedNeonF32(refInput, weights, want, refRows, k, n) {
		t.Fatal("packed NEON declined the finite checkpoint")
	}
	ctx := backend.NewContext().WithBackend(std)
	got, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, weights}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range want.Storage().F32()[:m*n] {
		value := got[0].Storage().F32()[i]
		if math.Float32bits(value) != math.Float32bits(v) {
			t.Fatalf("element %d = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(v))
		}
	}
}
