package cpu_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestMatrixProductViewsAndReusedDestination(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range [][3]int{{1, 31, 9}, {2, 67, 13}, {3, 29, 19}, {4, 33, 17}, {5, 37, 19}, {8, 41, 31}, {19, 37, 11}, {24, 37, 33}, {32, 33, 17}, {73, 71, 67}, {31, 0, 9}, {0, 13, 9}, {11, 7, 0}} {
			for _, at := range []bool{false, true} {
				for _, bt := range []bool{false, true} {
					t.Run(fmt.Sprint(dt, shape, at, bt), func(t *testing.T) {
						m, k, n := shape[0], shape[1], shape[2]
						makeView := func(rows, cols, seed int, trans bool) *tensor.Tensor {
							pr, pc := rows, cols
							if trans {
								pr, pc = cols, rows
							}
							backing := tensor.New(dt, tensor.Shape{pr + 3, pc + 5})
							x, err := backing.Slice(0, 1, 1+pr)
							if err != nil {
								t.Fatal(err)
							}
							x, err = x.Slice(1, 2, 2+pc)
							if err != nil {
								t.Fatal(err)
							}
							if trans {
								x, err = x.Transpose(0, 1)
								if err != nil {
									t.Fatal(err)
								}
							}
							for r := range rows {
								for c := range cols {
									x.SetF64(float64((13*r+17*c+seed)%29-14)/8, r, c)
								}
							}
							return x
						}
						a, b := makeView(m, k, 7, at), makeView(k, n, 11, bt)
						storage := tensor.Full(dt, tensor.Shape{m + 1, n}, -311)
						dst, err := storage.Slice(0, 0, m)
						if err != nil {
							t.Fatal(err)
						}
						if err = backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{dst}, nil); err != nil {
							t.Fatal(err)
						}
						for i := range m {
							for j := range n {
								var want float64
								for p := range k {
									want += a.AtF64(i, p) * b.AtF64(p, j)
								}
								if got := dst.AtF64(i, j); got != want {
									t.Fatalf("(%d,%d) = %g, want %g", i, j, got, want)
								}
							}
						}
						for j := range n {
							if storage.AtF64(m, j) != -311 {
								t.Fatal("write beyond destination view")
							}
						}
					})
				}
			}
		}
	}
}

func TestF32MatrixViewsPreserveExceptionalResults(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	a := tensor.Ones(tensor.F32, tensor.Shape{5, 17})
	raw := tensor.Ones(tensor.F32, tensor.Shape{9, 17})
	w, err := raw.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	raw.Storage().F32()[1] = math.Float32frombits(0x7fc01555)
	a.Storage().F32()[2] = math.Float32frombits(0xffc06789)
	raw.Storage().F32()[17] = float32(math.Inf(-1))
	apply := func(b *tensor.Tensor) []float32 {
		res, e := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
		if e != nil {
			t.Fatal(e)
		}
		return res[0].Storage().F32()
	}
	got, want := apply(w), apply(w.Contiguous())
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("element %d = %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}
