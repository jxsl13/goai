//go:build amd64 && goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestGemmWithoutFMA(t *testing.T) {
	if !gemmHasAVX {
		t.Skip("requires AVX")
	}
	previous := gemmHasFMA
	gemmHasFMA = false
	t.Cleanup(func() { gemmHasFMA = previous })

	t.Run("ordered products", func(t *testing.T) {
		const m, k, n = 7, 2, 13
		a := make([]float64, m*k)
		b := make([]float64, k*n)
		c := make([]float64, m*n)
		for i := range m {
			a[i*k], a[i*k+1] = -2, 1-0x1p-27
		}
		for j := range n {
			b[j], b[n+j] = 1, 1+0x1p-27
		}
		for i := range c {
			c[i] = 1
		}
		// Subtract two before the last product: rounding the product first
		// yields +0, whereas a fused multiply-add yields -2^-54.
		gemmF64Band(a, b, c, 1, 6, k, n)
		for i := range m {
			for j := range n {
				want := 0.0
				if i == 0 || i == 6 {
					want = 1
				}
				if v := c[i*n+j]; math.Float64bits(v) != math.Float64bits(want) {
					t.Fatalf("(%d,%d) = %g, want %g", i, j, v, want)
				}
			}
		}
	})

	t.Run("reused output view", func(t *testing.T) {
		const m, k, n = 3, 5, 11
		a := tensor.Full(tensor.F32, tensor.Shape{m, k}, 2)
		b := tensor.Full(tensor.F32, tensor.Shape{k, n}, 3)
		buf := tensor.Full(tensor.F32, tensor.Shape{m + 1, n}, -17)
		dst, err := buf.Slice(0, 0, m)
		if err != nil {
			t.Fatal(err)
		}
		if err := matmulInto(a, b, dst, m, k, n, true); err != nil {
			t.Fatal(err)
		}
		for i, v := range buf.Storage().F32() {
			want := float32(6 * k)
			if i >= m*n {
				want = -17
			}
			if v != want {
				t.Fatalf("storage[%d] = %g, want %g", i, v, want)
			}
		}
	})
}
