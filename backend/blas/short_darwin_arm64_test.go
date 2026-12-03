//go:build blas && cgo && darwin && arm64

package blas_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Exercise offset, padded operands with non-unit vector increments and output
// widths that end inside a worker's last column block.
func TestShortProductViews(t *testing.T) {
	ctx := backend.NewContext().WithBackend(native(t))
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range [][3]int{{2, 513, 1029}, {3, 1025, 2051}} {
			t.Run(fmt.Sprintf("%v/%v", dtype, shape), func(t *testing.T) {
				m, k, n := shape[0], shape[1], shape[2]
				a := matrix(t, dtype, m, k, true, 0)
				base := tensor.New(dtype, tensor.Shape{n + 1, k + 3})
				w, err := base.Slice(0, 1, n+1)
				w = mustView(t, w, err)
				w, err = w.Slice(1, 2, k+2)
				w = mustView(t, w, err)
				w, err = w.Transpose(0, 1)
				w = mustView(t, w, err)
				// Small dyadic values make every reduction exact in both precisions.
				for row := range m {
					for p := range k {
						a.SetF64(float64((row+3*p)%13-6)/8, row, p)
					}
				}
				for i := range base.Numel() {
					v := float64((31*i)%23-11) / 16
					if dtype == tensor.F64 {
						base.Storage().F64()[i] = v
					} else {
						base.Storage().F32()[i] = float32(v)
					}
				}
				dstBase := tensor.New(dtype, tensor.Shape{m + 1, n})
				for col := range n {
					dstBase.SetF64(123, m, col)
				}
				dst, err := dstBase.Slice(0, 0, m)
				dst = mustView(t, dst, err)
				err = backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, w}, []*tensor.Tensor{dst}, nil)
				if err != nil {
					t.Fatal(err)
				}
				for col := range n {
					if dstBase.AtF64(m, col) != 123 {
						t.Fatal("overwrote output guard")
					}
					if col%64 > 1 && col%64 != 63 && col != n-1 {
						continue
					}
					for row := range m {
						var want float64
						for p := range k {
							want += a.AtF64(row, p) * w.AtF64(p, col)
						}
						if got := dst.AtF64(row, col); got != want {
							t.Fatalf("(%d,%d) = %g, want %g", row, col, got, want)
						}
					}
				}
			})
		}
	}
}
