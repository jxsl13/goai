package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
)

// §V3/§V11 CROSS: ikj-order GEMM keeps the reference's k accumulation order, so
// the optimized result is bit-identical to backend/ref (tolerance 0) across
// square, non-square, and parallel (large-M) shapes and both dtypes.
func TestGemmCrossReferenceExact(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ref, _ := backend.Get(backend.Ref)

	shapes := []struct{ m, k, n int }{
		{1, 1, 1}, {2, 3, 4}, {5, 7, 3}, {64, 64, 64}, {128, 96, 32}, {200, 10, 7},
	}
	for _, s := range shapes {
		for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
			var a, b *tensor.Tensor
			if dtype == tensor.F64 {
				a = bench.RandF64(tensor.Shape{s.m, s.k}, 1)
				b = bench.RandF64(tensor.Shape{s.k, s.n}, 2)
			} else {
				a = bench.RandF32(tensor.Shape{s.m, s.k}, 1)
				b = bench.RandF32(tensor.Shape{s.k, s.n}, 2)
			}
			gc := run(t, cpu, backend.OpMatMul, a, b)
			gr := run(t, ref, backend.OpMatMul, a, b)
			assertMatMul(t, gc, gr, "matmul")
		}
	}
}

// Caller-owned output must have the same values as the allocating kernel and
// must overwrite stale data completely. This is the fixed-shape execution seam
// used by Muon's repeated Newton-Schulz products.
func TestGemmIntoMatchesAllocatingExactly(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, s := range []struct{ m, k, n int }{{1, 7, 3}, {8, 16, 8}, {64, 32, 48}} {
		for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
			var a, b, out *tensor.Tensor
			if dtype == tensor.F64 {
				a = bench.RandF64(tensor.Shape{s.m, s.k}, 31)
				b = bench.RandF64(tensor.Shape{s.k, s.n}, 32)
				out = tensor.New(tensor.F64, tensor.Shape{s.m, s.n})
				for i := range out.Storage().F64() {
					out.Storage().F64()[i] = 12345
				}
			} else {
				a = bench.RandF32(tensor.Shape{s.m, s.k}, 31)
				b = bench.RandF32(tensor.Shape{s.k, s.n}, 32)
				out = tensor.New(tensor.F32, tensor.Shape{s.m, s.n})
				for i := range out.Storage().F32() {
					out.Storage().F32()[i] = 12345
				}
			}
			want := run(t, cpu, backend.OpMatMul, a, b)
			if err := backend.ExecuteInto(ctx, backend.OpMatMul,
				[]*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
				t.Fatal(err)
			}
			if dtype == tensor.F64 {
				for i, got := range out.Storage().F64() {
					if math.Float64bits(got) != math.Float64bits(want.Storage().F64()[i]) {
						t.Fatalf("F64 matmul-into element %d = %v, allocating %v", i, got, want.Storage().F64()[i])
					}
				}
			} else {
				for i, got := range out.Storage().F32() {
					if math.Float32bits(got) != math.Float32bits(want.Storage().F32()[i]) {
						t.Fatalf("F32 matmul-into element %d = %v, allocating %v", i, got, want.Storage().F32()[i])
					}
				}
			}
		}
	}
}

func TestGemmIntoPreservesOutputViewSuffix(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, shape := range [][3]int{{2, 3, 5}, {64, 128, 128}} {
		m, k, n := shape[0], shape[1], shape[2]
		a := bench.RandF64(tensor.Shape{m, k}, 1)
		b := bench.RandF64(tensor.Shape{k, n}, 2)
		backing := tensor.New(tensor.F64, tensor.Shape{m + 1, n})
		for i := range backing.Storage().F64() {
			backing.Storage().F64()[i] = 17
		}
		view, err := backing.Slice(0, 0, m)
		if err != nil {
			t.Fatal(err)
		}
		want := run(t, cpu, backend.OpMatMul, a, b).Storage().F64()
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{view}, nil); err != nil {
			t.Fatal(err)
		}
		for i, v := range backing.Storage().F64() {
			expected := 17.0
			if i < m*n {
				expected = want[i]
			}
			if v != expected {
				t.Fatalf("shape %v: at %d got %g, want %g", shape, i, v, expected)
			}
		}
	}
}

func TestGemmIntoRejectsAliasedOutput(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	a := bench.RandF64(tensor.Shape{4, 4}, 41)
	b := bench.RandF64(tensor.Shape{4, 4}, 42)
	if err := backend.ExecuteInto(ctx, backend.OpMatMul,
		[]*tensor.Tensor{a, b}, []*tensor.Tensor{a}, nil); err == nil {
		t.Fatal("MatMulInto accepted an output that aliases its input")
	}
}

// Medium-m matmul (m in [4, 4·cores)) exercises the 2D tile×column grain split of the
// amd64 SIMD F32 dispatch — where there are fewer 4-row tiles than workers, so columns
// are split too. Odd n and m values that leave a partial final row tile stress the
// disjoint-range block math; the result must stay bit-identical to the reference.
func TestGemmMediumMCrossReference(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ref, _ := backend.Get(backend.Ref)
	for _, m := range []int{4, 5, 7, 8, 15, 16, 17, 33, 48, 65} {
		for _, s := range []struct{ k, n int }{
			{64, 2048}, {2048, 2048}, {5632, 2048}, {33, 1061}, {2048, 17},
		} {
			for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
				var a, b *tensor.Tensor
				if dtype == tensor.F64 {
					a = bench.RandF64(tensor.Shape{m, s.k}, 21)
					b = bench.RandF64(tensor.Shape{s.k, s.n}, 22)
				} else {
					a = bench.RandF32(tensor.Shape{m, s.k}, 21)
					b = bench.RandF32(tensor.Shape{s.k, s.n}, 22)
				}
				gc := run(t, cpu, backend.OpMatMul, a, b)
				gr := run(t, ref, backend.OpMatMul, a, b)
				assertMatMul(t, gc, gr, "matmul-mediumm")
			}
		}
	}
}

// Transposed-view operand: materialized then bit-identical to ref.
func TestGemmTransposedViewCross(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ref, _ := backend.Get(backend.Ref)
	a := bench.RandF64(tensor.Shape{8, 5}, 3)
	bt := bench.RandF64(tensor.Shape{7, 5}, 4)
	btv, _ := bt.Transpose(0, 1) // (5,7)
	gc := run(t, cpu, backend.OpMatMul, a, btv)
	gr := run(t, ref, backend.OpMatMul, a, btv)
	assertMatMul(t, gc, gr, "matmul-transposed")
}

func benchMatMul(b *testing.B, name backend.Name, dtype tensor.Dtype, sz int) {
	be, _ := backend.Get(name)
	ctx := backend.NewContext().WithBackend(be)
	var a, c *tensor.Tensor
	if dtype == tensor.F64 {
		a, c = bench.RandF64(tensor.Shape{sz, sz}, 1), bench.RandF64(tensor.Shape{sz, sz}, 2)
	} else {
		a, c = bench.RandF32(tensor.Shape{sz, sz}, 1), bench.RandF32(tensor.Shape{sz, sz}, 2)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, c}, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMatMulF64_128_cpu(b *testing.B)  { benchMatMul(b, backend.CPU, tensor.F64, 128) }
func BenchmarkMatMulF64_256_cpu(b *testing.B)  { benchMatMul(b, backend.CPU, tensor.F64, 256) }
func BenchmarkMatMulF64_512_cpu(b *testing.B)  { benchMatMul(b, backend.CPU, tensor.F64, 512) }
func BenchmarkMatMulF64_1024_cpu(b *testing.B) { benchMatMul(b, backend.CPU, tensor.F64, 1024) }
func BenchmarkMatMulF32_128_cpu(b *testing.B)  { benchMatMul(b, backend.CPU, tensor.F32, 128) }
func BenchmarkMatMulF32_1024_cpu(b *testing.B) { benchMatMul(b, backend.CPU, tensor.F32, 1024) }

func TestGemmIntoWrappedBuffers(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	const k, n = 64, 4096
	data := make([]float32, k+k*n+n)
	a := tensor.WrapFloat32(tensor.Shape{1, k}, data[:k])
	b := tensor.WrapFloat32(tensor.Shape{k, n}, data[k:k+k*n])
	for _, offset := range []int{0, k - 1, k, k + k*n - 1, k + k*n} {
		out := tensor.WrapFloat32(tensor.Shape{1, n}, data[offset:offset+n])
		err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil)
		if (err == nil) != (offset == k+k*n) {
			t.Fatalf("offset %d: unexpected error %v", offset, err)
		}
	}
}
