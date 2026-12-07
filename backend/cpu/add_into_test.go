package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAddIntoOverlappingStorage(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, broadcast := range []bool{false, true} {
			const rows, cols = 129, 513
			storage := tensor.New(dtype, tensor.Shape{rows + 1, cols})
			for i := range rows + 1 {
				for j := range cols {
					storage.SetF64(math.Sin(float64(i*cols+j)), i, j)
				}
			}
			a, err := storage.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			out, err := storage.Slice(0, 0, rows)
			if err != nil {
				t.Fatal(err)
			}
			b := out
			if broadcast {
				b, err = storage.Slice(0, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
			}
			in := []*tensor.Tensor{a, b}
			want, err := backend.Execute(ctx, backend.OpAdd, in, nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := backend.ExecuteInto(ctx, backend.OpAdd, in, []*tensor.Tensor{out}, nil); err != nil {
				t.Fatal(err)
			}
			for i := range rows {
				for j := range cols {
					got, ref := out.AtF64(i, j), want[0].AtF64(i, j)
					if math.Float64bits(got) != math.Float64bits(ref) {
						t.Fatalf("%v broadcast %v at (%d,%d) = %x, want %x", dtype, broadcast, i, j, got, ref)
					}
				}
			}
		}
	}
}
