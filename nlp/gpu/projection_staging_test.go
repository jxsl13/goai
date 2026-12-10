package gpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQuantizedProjectionStaging(t *testing.T) {
	// Non-contiguous F64 model weights must be converted in logical row order.
	source := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	w, err := source.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	var staged *tensor.Tensor
	ops := backendOps{quantizeF32: func(input *tensor.Tensor) (qweight, error) { staged = input; return nil, nil }}
	var d Decoder
	check := func(width int, want []float32) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if staged == nil || staged.Dtype() != tensor.F32 || !staged.Shape().Equal(tensor.Shape{3, width}) || !slices.Equal(staged.Storage().F32(), want) {
			t.Fatalf("unexpected staged projection for width %d", width)
		}
		staged = nil
	}
	d.mkLinS(nil, ops, &err)(w, 2)
	check(2, []float32{2, 8, 4, 10, 6, 12})
	d.mkFused2(nil, ops, &err)(w, w)
	check(4, []float32{1, 4, 1, 4, 2, 5, 2, 5, 3, 6, 3, 6})
	d.mkFused(nil, ops, &err)(w, w, w)
	check(6, []float32{1, 4, 1, 4, 1, 4, 2, 5, 2, 5, 2, 5, 3, 6, 3, 6, 3, 6})
}
