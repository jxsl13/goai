package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestMatmulTransposedLeftQuadViews(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			if dtype == tensor.F32 && f32NativeKernels {
				t.Skip("the native Float32 route has its own accumulation contract")
			}
			const rows, features, cols = 72, 259, 4
			base := gemmOffsetSubview(t, dtype, features, rows, 2)
			left, err := base.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			right := gemmOffsetSubview(t, dtype, features, cols, 2)
			out := tensor.New(dtype, tensor.Shape{rows, cols})
			if !gemmLeftTransposedQuad(left, right, out, rows, features) {
				t.Fatal("expected the four-column NEON path")
			}
			checkMatmulViewBits(t, left, right)

			left.SetF64(math.Float64frombits(0x7ff8000020000000), rows-1, features-1)
			right.SetF64(math.Float64frombits(0x7ff8000200000000), features-1, cols-1)
			checkMatmulViewBits(t, left, right)

			if dtype == tensor.F32 {
				long := tensor.New(dtype, tensor.Shape{1024, 128})
				lt, err := long.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				r := tensor.New(dtype, tensor.Shape{1024, cols})
				if gemmLeftTransposedQuad(lt, r, tensor.New(dtype, tensor.Shape{128, cols}), 128, 1024) {
					t.Fatal("expected the paired path for a long reduction with few rows")
				}
			}
		})
	}
}
