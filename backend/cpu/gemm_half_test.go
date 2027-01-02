package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfMatMul(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	ref := ctx.WithBackend(backend.Reference())
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			fixture := func(rows, cols int, tr bool, seed uint64) *tensor.Tensor {
				if tr {
					rows, cols = cols, rows
				}
				x := tensor.Randn(dt, seed, tensor.Shape{rows, cols + 3})
				y, err := x.Slice(1, 1, 1+cols)
				if err != nil {
					t.Fatal(err)
				}
				if tr {
					y, err = y.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				return y
			}
			for _, size := range [][3]int{{1, 13, 7}, {1, 1027, 131}, {1, 4096, 128}, {5, 257, 17}, {67, 259, 131}, {16, 260, 64}, {32, 128, 96}, {16, 512, 32}} {
				m, k, n := size[0], size[1], size[2]
				for layout := range 4 {
					a, b := fixture(m, k, layout&1 != 0, 31), fixture(k, n, layout&2 != 0, 53)
					in := []*tensor.Tensor{a, b}
					want, err := backend.Execute(ref, backend.OpMatMul, in, nil)
					if err != nil {
						t.Fatal(err)
					}
					check := func(got *tensor.Tensor) {
						t.Helper()
						for i, w := range want[0].Storage().U16()[:m*n] {
							if v := got.Storage().U16()[i]; v != w {
								t.Fatalf("%v layout %d index %d: got %04x want %04x", size, layout, i, v, w)
							}
						}
					}
					got, err := backend.Execute(ctx, backend.OpMatMul, in, nil)
					if err != nil {
						t.Fatal(err)
					}
					check(got[0])
					dst := tensor.Full(dt, tensor.Shape{m, n}, -1)
					if err := backend.ExecuteInto(ctx, backend.OpMatMul, in, []*tensor.Tensor{dst}, nil); err != nil {
						t.Fatal(err)
					}
					check(dst)
					halfMatMulPanels(a, b, dst, m, k, n)
					check(dst)
				}
			}
			a := tensor.New(dt, tensor.Shape{32, 128})
			b := tensor.New(dt, tensor.Shape{128, 96})
			a.SetF64(4096, 0, 0)
			a.SetF64(1, 0, 1)
			a.SetF64(-4096, 0, 2)
			b.SetF64(4096, 0, 0)
			b.SetF64(1, 1, 0)
			b.SetF64(4096, 2, 0)
			a.SetF64(math.Inf(1), 3, 5)
			b.SetF64(math.NaN(), 7, 21)
			in := []*tensor.Tensor{a, b}
			got, err := backend.Execute(ctx, backend.OpMatMul, in, nil)
			if err != nil {
				t.Fatal(err)
			}
			if got[0].AtF64(0, 0) != 1 {
				t.Fatal("lost small term in FP64 dot")
			}
			want, err := backend.Execute(ref, backend.OpMatMul, in, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range want[0].Storage().U16() {
				if v := got[0].Storage().U16()[i]; v != w {
					t.Fatalf("exceptional value %d got %04x want %04x", i, v, w)
				}
			}
			zero := []*tensor.Tensor{tensor.New(dt, tensor.Shape{7, 0}), tensor.New(dt, tensor.Shape{0, 3})}
			dst := tensor.Ones(dt, tensor.Shape{7, 3})
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, zero, []*tensor.Tensor{dst}, nil); err != nil {
				t.Fatal(err)
			}
			for _, v := range dst.Storage().U16() {
				if v != 0 {
					t.Fatal("empty contraction retained previous output")
				}
			}
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, tensor.Ones(dt, tensor.Shape{128, 128})}, []*tensor.Tensor{a}, nil); err == nil {
				t.Fatal("accepted aliased output")
			}
		})
	}
}

func TestHalfMatMulLargePanel(t *testing.T) {
	if halfAMX == nil {
		t.Skip("requires physical M2 matrix kernels")
	}
	const m, k, n = 1040, 2048, 32
	a := tensor.New(tensor.BF16, tensor.Shape{m, k})
	b := tensor.New(tensor.BF16, tensor.Shape{k, n})
	for i := range m {
		a.SetF64(float64(i%13-6), i, i)
	}
	for i := range m {
		for j := range n {
			b.SetF64(float64((i+j)%7-3), i, j)
		}
	}
	out := tensor.New(tensor.BF16, tensor.Shape{m, n})
	if !halfAMX(a, b, out, m, k, n) {
		t.Fatal("large panel declined")
	}
	for i := range m {
		for j := range n {
			want := float64((i%13 - 6) * ((i+j)%7 - 3))
			if out.AtF64(i, j) != want {
				t.Fatalf("row %d col %d", i, j)
			}
		}
	}
}
