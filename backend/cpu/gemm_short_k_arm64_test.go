package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestMatmulShortTransposedRightBits(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			if dtype == tensor.F32 && f32NativeKernels {
				t.Skip("the native Float32 route has its own accumulation contract")
			}
			const rows, columns = 33, 132
			for _, k := range []int{2, 4} {
				a := gemmOffsetSubview(t, dtype, rows, k, 0)
				b, err := gemmOffsetSubview(t, dtype, columns, k, 0).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				a.SetF64(-math.SmallestNonzeroFloat32, rows-1, k-1)
				b.SetF64(math.Copysign(0, -1), 0, columns-1)
				out := tensor.New(dtype, tensor.Shape{rows, columns})
				if !matmulShortTransposedRight(a, b, out, rows, k, columns) {
					t.Fatal("expected the short transposed-right path")
				}
				checkMatmulViewBits(t, a, b)
				a.SetF64(math.NaN(), 0, 0)
				if matmulShortTransposedRight(a, b, out, rows, k, columns) {
					t.Fatal("expected NaN replay through the ordinary kernel")
				}
				checkMatmulViewBits(t, a, b)
			}
		})
	}
}
