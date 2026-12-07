package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestMatmulDenseNarrowBits(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			if dtype == tensor.F32 && f32NativeKernels {
				t.Skip("the native Float32 route has its own accumulation contract")
			}
			const rows, features = 20, 66
			for _, cols := range []int{2, 4} {
				a := gemmOffsetSubview(t, dtype, rows, features, 0)
				b := gemmOffsetSubview(t, dtype, features, cols, 0)
				a.SetF64(-math.SmallestNonzeroFloat32, rows-1, features-1)
				b.SetF64(math.Copysign(0, -1), 0, cols-1)
				out := tensor.Full(dtype, tensor.Shape{rows, cols}, 71)
				if !matmulDenseNarrow(a, b, out, rows, features, cols) {
					t.Fatal("expected the native narrow product")
				}
				want := make([]float64, rows*cols)
				if dtype == tensor.F32 {
					gemmF32Band(a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], want, 0, rows, features, cols)
				} else {
					gemmF64BandPortable(a.Storage().F64()[a.Offset():], b.Storage().F64()[b.Offset():], want, 0, rows, features, cols)
				}
				for i, value := range want {
					got := out.AtF64(i/cols, i%cols)
					if dtype == tensor.F32 {
						value = float64(float32(value))
					}
					if math.Float64bits(got) != math.Float64bits(value) {
						t.Fatalf("width %d element %d = %x, want %x", cols, i, got, value)
					}
				}
				a.SetF64(math.NaN(), 0, 0)
				if matmulDenseNarrow(a, b, out, rows, features, cols) {
					t.Fatal("expected NaN replay through the ordinary kernel")
				}
				if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
				if !math.IsNaN(out.AtF64(0, 0)) {
					t.Fatal("NaN was lost during replay")
				}
			}
		})
	}
}
