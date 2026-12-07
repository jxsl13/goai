package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAddBiasIntoOverlappingStorage(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	const rows = 129
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, cols := range []int{512, 513} {
			for _, offset := range []int{0, 1} {
				storage := tensor.New(dtype, tensor.Shape{rows + offset, cols})
				for i := range rows + offset {
					for j := range cols {
						storage.SetF64(math.Sin(float64(i*cols+j)), i, j)
					}
				}
				rowView, err := storage.Slice(0, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				bias, err := rowView.Reshape(tensor.Shape{cols})
				if err != nil {
					t.Fatal(err)
				}
				in, err := storage.Slice(0, offset, rows+offset)
				if err != nil {
					t.Fatal(err)
				}
				out, err := storage.Slice(0, 0, rows)
				if err != nil {
					t.Fatal(err)
				}
				want := make([]float64, rows*cols)
				for i := range rows {
					for j := range cols {
						value := in.AtF64(i, j) + bias.AtF64(j)
						if dtype == tensor.F32 {
							value = float64(float32(value))
						}
						want[i*cols+j] = value
					}
				}
				if err := backend.ExecuteInto(ctx, backend.OpAddBias, []*tensor.Tensor{in, bias}, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
				for i := range rows {
					for j := range cols {
						got, ref := out.AtF64(i, j), want[i*cols+j]
						if math.Float64bits(got) != math.Float64bits(ref) {
							t.Fatalf("%v cols %d offset %d at (%d,%d) = %x, want %x", dtype, cols, offset, i, j, got, ref)
						}
					}
				}
			}
		}
	}
}
