//go:build blas && cgo && (darwin || linux)

package blas_test

import (
	"fmt"
	"math"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	"github.com/jxsl13/goai/tensor"
)

func native(t *testing.T) backend.Backend {
	t.Helper()
	b, ok := backend.Get(backend.BLAS)
	if !ok {
		t.Fatal("BLAS backend unavailable")
	}
	return b
}

func mustView(t *testing.T, x *tensor.Tensor, err error) *tensor.Tensor {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func matrix(t *testing.T, dtype tensor.Dtype, rows, cols int, transposed bool, seed float64) *tensor.Tensor {
	t.Helper()
	h, w := rows, cols
	if transposed {
		h, w = w, h
	}
	base := tensor.New(dtype, tensor.Shape{h + 2, w + 3})
	x, err := base.Slice(0, 1, h+1)
	x = mustView(t, x, err)
	x, err = x.Slice(1, 2, w+2)
	x = mustView(t, x, err)
	if transposed {
		x, err = x.Transpose(0, 1)
		x = mustView(t, x, err)
	}
	for i := range rows {
		for j := range cols {
			x.SetF64(math.Sin(float64(17*i+j)+seed), i, j)
		}
	}
	return x
}

func TestProducts(t *testing.T) {
	b := native(t)
	ctx := backend.NewContext().WithBackend(b)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range [][3]int{{3, 5, 7}, {1, 13, 9}, {4, 17, 1}, {1, 23, 1}, {4, 1, 7}, {0, 4, 8}, {4, 5, 0}, {5, 0, 7}} {
			for _, ta := range []bool{false, true} {
				for _, tb := range []bool{false, true} {
					t.Run(fmt.Sprintf("%v/%v/%t/%t", dtype, shape, ta, tb), func(t *testing.T) {
						checkProduct(t, ctx, dtype, shape, ta, tb)
					})
				}
			}
		}
	}
}

func checkProduct(t *testing.T, ctx *backend.Context, dtype tensor.Dtype, shape [3]int, ta, tb bool) {
	t.Helper()
	m, k, n := shape[0], shape[1], shape[2]
	a, w := matrix(t, dtype, m, k, ta, .25), matrix(t, dtype, k, n, tb, .75)
	inputs := []*tensor.Tensor{a, w}
	got, err := backend.Execute(ctx, backend.OpMatMul, inputs, nil)
	if err != nil {
		t.Fatal(err)
	}
	base := tensor.New(dtype, tensor.Shape{m + 1, n})
	for i := range m + 1 {
		for j := range n {
			base.SetF64(123, i, j)
		}
	}
	dst, err := base.Slice(0, 0, m)
	dst = mustView(t, dst, err)
	if err := backend.ExecuteInto(ctx, backend.OpMatMul, inputs, []*tensor.Tensor{dst}, nil); err != nil {
		t.Fatal(err)
	}
	for i := range m {
		for j := range n {
			var want float64
			for p := range k {
				want += a.AtF64(i, p) * w.AtF64(p, j)
			}
			tol := 1e-12
			if dtype == tensor.F32 {
				tol = 1e-5
			}
			for _, y := range []*tensor.Tensor{got[0], dst} {
				if v := y.AtF64(i, j); !(math.Abs(v-want) <= tol) {
					t.Fatalf("(%d,%d) = %g, want %g", i, j, v, want)
				}
			}
		}
	}
	for j := range n {
		if base.AtF64(m, j) != 123 {
			t.Fatal("overwrote output guard")
		}
	}
}

func TestSelectionAndGradients(t *testing.T) {
	b := native(t)
	if backend.Default().Name() == backend.BLAS {
		t.Fatal("native BLAS selected by default")
	}
	if _, ok := b.Kernel(backend.OpMatMul, tensor.F16); ok {
		t.Fatal("advertised unsupported dtype")
	}
	tape := autograd.NewTapeOn(b)
	a := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{1, 2, 3, 4})
	w := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{5, 7})
	y, err := backend.Execute(tape.Context(), backend.OpMatMul, []*tensor.Tensor{a, w}, nil)
	if err != nil {
		t.Fatal(err)
	}
	g := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{2, 3})
	if err := tape.BackwardGrad(y[0], g); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{10, 14, 15, 21} {
		if got := tape.Grad(a).AtF64(i/2, i%2); got != want {
			t.Fatalf("grad A[%d] = %g, want %g", i, got, want)
		}
	}
	for i, want := range []float64{11, 16} {
		if got := tape.Grad(w).AtF64(i, 0); got != want {
			t.Fatalf("grad W[%d] = %g, want %g", i, got, want)
		}
	}
	ctx := backend.NewContext().WithOpBackend(backend.OpMatMul, backend.BLAS)
	out, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, w}, nil)
	if err != nil || out[0].AtF64(1, 0) != 43 {
		t.Fatalf("routed product: %v, %v", out, err)
	}
}

func TestInvalidProducts(t *testing.T) {
	ctx := backend.NewContext().WithBackend(native(t))
	mat := tensor.New(tensor.F64, tensor.Shape{2, 2})
	input := []*tensor.Tensor{mat, mat}
	offset, err := tensor.New(tensor.F64, tensor.Shape{3, 2}).Slice(0, 1, 3)
	offset = mustView(t, offset, err)
	for _, out := range []*tensor.Tensor{mat, nil, offset, tensor.New(tensor.F32, mat.Shape()), tensor.New(tensor.F64, tensor.Shape{2, 1})} {
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, input, []*tensor.Tensor{out}, nil); err == nil {
			t.Fatal("accepted invalid destination")
		}
	}
	for _, in := range [][]*tensor.Tensor{{mat}, {mat, tensor.New(tensor.F32, mat.Shape())}, {mat, tensor.New(tensor.F64, tensor.Shape{2})}, {mat, tensor.New(tensor.F64, tensor.Shape{3, 2})}} {
		if _, err := backend.Execute(ctx, backend.OpMatMul, in, nil); err == nil {
			t.Fatal("accepted invalid inputs")
		}
	}
	if strconv.IntSize > 32 {
		big := int64(math.MaxInt32) + 1
		a := tensor.New(tensor.F64, tensor.Shape{int(big), 0})
		w := tensor.New(tensor.F64, tensor.Shape{0, 2})
		if _, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, w}, nil); err == nil {
			t.Fatal("accepted unrepresentable size")
		}
	}
}

func Example() {
	b, ok := backend.Get(backend.BLAS)
	if !ok {
		return
	}
	ctx := backend.NewContext().WithBackend(b)
	a := tensor.FromFloat64(tensor.Shape{1, 2}, []float64{2, 3})
	w := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{5, 7})
	y, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, w}, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(y[0].AtF64(0, 0))
	// Output: 31
}
