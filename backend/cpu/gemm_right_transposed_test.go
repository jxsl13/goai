package cpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestRightTransposedF64MatchesMaterialized(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	bitsEqual := func(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) }
	patterns := []uint64{0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000034, 0x7ff8000000000056, 1, 1<<63 | 1, 0x3ff123456789abcf, 0xffefffffffffffff, 0x7fefffffffffffff}
	for _, s := range [][3]int{{1, 8, 8}, {1, 65, 17}, {2, 17, 13}, {3, 31, 9}, {4, 65, 32}, {7, 11, 15}, {8, 64, 16}, {15, 7, 9}, {16, 23, 19}, {17, 33, 23}, {32, 65, 25}, {64, 20, 36}, {65, 11, 19}, {65, 69, 73}, {128, 128, 129}, {129, 128, 129}} {
		m, k, n := s[0], s[1], s[2]
		for _, special := range []bool{false, true} {
			aBase := tensor.New(tensor.F64, tensor.Shape{k + 1, m + 3})
			bBase := tensor.New(tensor.F64, tensor.Shape{n + 1, k + 3})
			for seed, x := range []*tensor.Tensor{aBase, bBase} {
				for i := range x.Storage().F64() {
					v := math.Sin(float64(i)*.143+float64(seed)) * math.Cos(float64(i/11)*.047)
					if special {
						v = math.Float64frombits(patterns[(i*3+seed*5)%len(patterns)])
					}
					x.Storage().F64()[i] = v
				}
			}
			a, err := aBase.Slice(0, 1, k+1)
			check(err)
			a, err = a.Slice(1, 2, m+2)
			check(err)
			a, err = a.Transpose(0, 1)
			check(err)
			b, err := bBase.Slice(0, 1, n+1)
			check(err)
			b, err = b.Slice(1, 1, k+1)
			check(err)
			b, err = b.Transpose(0, 1)
			check(err)
			xBefore, wBefore := slices.Clone(aBase.Storage().F64()), slices.Clone(bBase.Storage().F64())
			want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a.Contiguous(), b.Contiguous()}, nil)
			check(err)
			got, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
			check(err)
			out := tensor.New(tensor.F64, tensor.Shape{m, n})
			for i := range out.Storage().F64() {
				out.Storage().F64()[i] = math.NaN()
			}
			check(backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil))
			for _, v := range []*tensor.Tensor{got[0], out} {
				for i, x := range v.Storage().F64() {
					w := want[0].Storage().F64()[i]
					if !bitsEqual(x, w) {
						t.Fatalf("%v special=%v, element %d: %016x != %016x", s, special, i, math.Float64bits(x), math.Float64bits(w))
					}
				}
			}
			if !slices.EqualFunc(xBefore, aBase.Storage().F64(), bitsEqual) || !slices.EqualFunc(wBefore, bBase.Storage().F64(), bitsEqual) {
				t.Fatalf("input changed for %v", s)
			}
		}
	}
}

func TestRightTransposedF64CancellationAndGuards(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, m := range []int{1, 2, 7, 8, 17, 64} {
		const k, n = 9, 15
		a := tensor.New(tensor.F64, tensor.Shape{m, k})
		w := tensor.New(tensor.F64, tensor.Shape{n, k})
		for row := range m {
			ar := a.Storage().F64()[row*k:][:k]
			ar[0], ar[1], ar[3] = -math.MaxFloat64, math.MaxFloat64, math.Copysign(0, -1)
		}
		for col := range n {
			br := w.Storage().F64()[col*k:][:k]
			br[0], br[1] = 1, math.Nextafter(1, 2)
			if col%3 == 0 {
				br[0], br[1] = 0, math.Copysign(0, -1)
			}
		}
		b, err := w.Transpose(0, 1)
		check(err)
		want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b.Contiguous()}, nil)
		check(err)
		backing := tensor.New(tensor.F64, tensor.Shape{m + 1, n})
		out, err := backing.Slice(0, 0, m)
		check(err)
		const sentinel = uint64(0x7ff8000000000034)
		for i := range backing.Storage().F64() {
			backing.Storage().F64()[i] = math.Float64frombits(sentinel)
		}
		check(backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil))
		for i, val := range backing.Storage().F64() {
			bits := sentinel
			if i < m*n {
				bits = math.Float64bits(want[0].Storage().F64()[i])
			}
			if math.Float64bits(val) != bits {
				t.Fatalf("m=%d, element %d = %016x, want %016x", m, i, math.Float64bits(val), bits)
			}
		}
	}
}
