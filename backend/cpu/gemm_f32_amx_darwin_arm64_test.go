//go:build !goexperiment.simd

package cpu

import (
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestFloat32AMXMatchesPortable(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	t.Run("partial row tile", func(t *testing.T) {
		// The helper's oracle is a single serial band. For two different
		// NaNs the band size affects operand order. Check parallel replay
		// against the actual parallel baseline separately below.
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
		testWidenedMatMulBits(t, matmulWidenedF32AMX, 9, 129, 8192)
	})
	t.Run("one tile", func(t *testing.T) {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, 16, 35, 32)
	})
	t.Run("multiple tiles", func(t *testing.T) {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, 64, 261, 160)
	})
}

func TestFloat32AMXOddTileDrain(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, k, n = 48, 35, 64
	a := widenedFixture(t, m, k, false, 13)
	b := widenedFixture(t, k, n, true, 31)
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	acc := make([]float64, m*n)
	gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), acc, 0, m, k, n)
	if !matmulWidenedF32AMX(a, b, out, m, k, n) {
		t.Fatal("finite product rejected")
	}
	for i, x := range out.Storage().F32() {
		if math.Float32bits(x) != math.Float32bits(float32(acc[i])) {
			t.Fatalf("element %d got %g want %g", i, x, float32(acc[i]))
		}
	}
	// Exercise the exceptional scan at the last element of the last tile.
	a = tensor.Full(tensor.F32, tensor.Shape{m, k}, 1)
	b = tensor.Full(tensor.F32, tensor.Shape{k, n}, 1)
	a.SetF64(math.MaxFloat32, m-1, k-1)
	b.SetF64(2, k-1, n-1)
	if !matmulWidenedF32AMX(a, b, out, m, k, n) || !math.IsInf(out.AtF64(m-1, n-1), 1) {
		t.Fatal("positive overflow must survive narrowing")
	}
	b.SetF64(math.NaN(), k-1, n-1)
	if matmulWidenedF32AMX(a, b, out, m, k, n) {
		t.Fatal("expected NaN replay")
	}
}

func TestVocabularyRowsAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, n = 4096, 128
	for _, k := range []int{2, 3, 4, 7, 8, 17, 31} {
		a := widenedFixture(t, m, k, true, 13)
		b := widenedFixture(t, k, n, false, 31)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
		if !matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatal("missed short contraction")
		}
		want := make([]float64, m*n)
		gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, 0, m, k, n)
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
				t.Fatalf("k=%d element %d got %x want %x", k, i, v, float32(want[i]))
			}
		}
		a.SetF64(math.NaN(), m-1, k-1)
		if matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatal("NaN should trigger replay")
		}
	}
}

func TestPartialAMXRowsParallelReplay(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, k, n = 9, 129, 8192
	a, b := widenedFixture(t, m, k, true, 13), widenedFixture(t, k, n, true, 31)
	ctx := backend.NewContext().WithBackend(std)
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	want := make([]float32, m*n)
	for _, bad := range []bool{false, true} {
		if bad {
			a.Storage().F32()[a.Offset()] = math.Float32frombits(0x7fc00123)
			b.Storage().F32()[b.Offset()] = math.Float32frombits(0x7fc00456)
		}
		gemmF32(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, m, k, n)
		if ok := matmulWidenedF32AMX(a, b, out, m, k, n); ok == bad {
			t.Fatalf("accepted=%v bad=%v", ok, bad)
		}
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
			t.Fatal(err)
		}
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("element %d got %08x want %08x", i, math.Float32bits(v), math.Float32bits(want[i]))
			}
		}
	}
}

func TestShortWideHeadGradientAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	const m, n = 128, 4096
	for _, k := range []int{8, 17, 31} {
		a := widenedFixture(t, m, k, true, 13)
		b := widenedFixture(t, k, n, false, 31)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
		if !matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatal("short wide head declined")
		}
		want := make([]float64, m*n)
		gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, 0, m, k, n)
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
				t.Fatalf("k=%d element %d got %x want %x", k, i, v, float32(want[i]))
			}
		}
		a.SetF64(math.NaN(), m-1, k-1)
		if matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatal("NaN should trigger replay")
		}
	}
}

func TestRoutedAMXTails(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	for _, shape := range [][3]int{
		{3, 128, 256}, {7, 65, 96}, {8, 64, 128}, {15, 128, 64},
		{17, 65, 96}, {31, 64, 128}, {33, 256, 128}, {63, 128, 64},
		{65, 128, 256}, {73, 768, 384}, {197, 64, 128}, {255, 256, 64},
	} {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, shape[0], shape[1], shape[2])
	}
}

func TestRoutedAMXGradient(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	for _, k := range []int{3, 4, 5, 6, 7, 8, 9, 16, 23, 31} {
		const m, n = 128, 64
		a, b := widenedFixture(t, m, k, true, 13), widenedFixture(t, k, n, false, 31)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, -4)
		if !matmulWidenedF32AMX(a, b, out, m, k, n) {
			t.Fatalf("missed gradient k=%d", k)
		}
		acc := make([]float64, m*n)
		gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), acc, 0, m, k, n)
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(float32(acc[i])) {
				t.Fatalf("k=%d element %d got %g want %g", k, i, v, float32(acc[i]))
			}
		}
	}
}

func TestConcurrentAMXExpertPanels(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	// Mix shapes and data across concurrent calls, including both sides
	// of the 64K-element left panel limit.
	for i, shape := range [][3]int{
		{128, 256, 128}, {256, 256, 64}, {272, 256, 64},
		{71, 768, 384}, {193, 128, 64}, {128, 128, 256}, {96, 129, 128},
	} {
		t.Run(tensor.Shape(shape[:]).String(), func(t *testing.T) {
			t.Parallel()
			m, k, n := shape[0], shape[1], shape[2]
			a := widenedFixture(t, m, k, i%2 == 0, 13+i)
			b := widenedFixture(t, k, n, i%2 != 0, 31+i)
			acc := make([]float64, m*n)
			gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), acc, 0, m, k, n)
			for range 4 {
				out := tensor.Full(tensor.F32, tensor.Shape{m, n}, -4)
				if !matmulWidenedF32AMX(a, b, out, m, k, n) {
					t.Fatal("missed expert product")
				}
				for j, v := range out.Storage().F32() {
					if math.Float32bits(v) != math.Float32bits(float32(acc[j])) {
						t.Fatalf("element %d got %g want %g", j, v, float32(acc[j]))
					}
				}
			}
		})
	}
}

func TestLowRankAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	for _, shape := range [][3]int{{1024, 8, 1024}, {16, 8, 1024}, {67, 16, 512}, {128, 8, 256}, {8, 16, 1024}} {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, shape[0], shape[1], shape[2])
	}
	for _, tc := range []struct {
		m, k, n int
		left    bool
	}{{8, 1024, 1024, true}, {8, 64, 1024, true}, {16, 1024, 1024, false}} {
		m, k, n := tc.m, tc.k, tc.n
		a, b := widenedFixture(t, m, k, tc.left, 13), widenedFixture(t, k, n, !tc.left, 31)
		kernel := matmulRightTransposedF32
		if tc.left {
			kernel = matmulWidenedF32AMX
		}
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, -4)
		if !kernel(a, b, out, m, k, n) {
			t.Fatalf("missed gradient %v", tc)
		}
		want := make([]float64, m*n)
		gemmF32Band(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want, 0, m, k, n)
		for i, v := range out.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
				t.Fatalf("%v element %d got %g want %g", tc, i, v, float32(want[i]))
			}
		}
	}
}

func TestNarrowAdapterAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	for _, size := range [][2]int{{64, 128}, {96, 259}, {128, 512}} {
		testWidenedMatMulBits(t, matmulWidenedF32AMX, size[0], size[1], 16)
	}
}

func BenchmarkNarrowAdapterAMX(b *testing.B) {
	if !bf16amx.Available() {
		b.Skip("physical M2 AMX is unavailable")
	}
	for _, m := range []int{64, 96, 128} {
		for _, k := range []int{128, 256, 512} {
			for _, tr := range []bool{false, true} {
				a := tensor.Randn(tensor.F32, 7, tensor.Shape{m, k})
				x := tensor.Randn(tensor.F32, 8, tensor.Shape{k, 16})
				if tr {
					x, _ = tensor.Randn(tensor.F32, 8, tensor.Shape{16, k}).Transpose(0, 1)
				}
				out := tensor.New(tensor.F32, tensor.Shape{m, 16})
				for _, mode := range []string{"NEON", "AMX"} {
					b.Run(fmt.Sprintf("%s/%dx%d-%t", mode, m, k, tr), func(b *testing.B) {
						kernel := matmulWidenedF32NEON
						if mode == "AMX" {
							kernel = matmulWidenedF32AMX
						}
						if !kernel(a, x, out, m, k, 16) {
							b.Fatal("kernel declined")
						}
						b.ReportAllocs()
						for b.Loop() {
							kernel(a, x, out, m, k, 16)
						}
					})
				}
			}
		}
	}
}

func TestDirectNarrowAMX(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("physical M2 AMX is unavailable")
	}
	for _, size := range [][3]int{{16, 1024, 8}, {64, 512, 16}, {128, 256, 8}, {32, 259, 16}, {1024, 16, 8}, {512, 64, 16}} {
		testWidenedMatMulBits(t, directNarrowAMX, size[0], size[1], size[2])
	}
}
