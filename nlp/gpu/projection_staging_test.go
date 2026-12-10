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

func TestFusedProjectionColumnOffsets(t *testing.T) {
	const rows, srcCols = rowBlock + 3, 269
	const leftWidth, rightWidth = 131, 129
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64, tensor.F16, tensor.BF16} {
		t.Run(dtype.String(), func(t *testing.T) {
			// Offset views with padding between rows span multiple output chunks.
			base := tensor.New(dtype, tensor.Shape{rows + 2, srcCols})
			for i := range rows + 2 {
				for j := range srcCols {
					base.SetF64(float64((i*srcCols+j)%8191)/7, i, j)
				}
			}
			src, err := base.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			left, err := src.Slice(1, 1, 1+leftWidth)
			if err != nil {
				t.Fatal(err)
			}
			right, err := src.Slice(1, 137, 137+rightWidth)
			if err != nil {
				t.Fatal(err)
			}
			empty := tensor.New(dtype, tensor.Shape{rows, 0})
			got, stride := fusedProjectionData(left, empty, right)
			if stride != leftWidth+rightWidth || len(got) != rows*stride {
				t.Fatalf("invalid fused dimensions: length %d, stride %d", len(got), stride)
			}
			for i := range rows {
				for j := range stride {
					col := 1 + j
					if j >= leftWidth {
						col = 137 + j - leftWidth
					}
					want := float32(base.AtF64(i+1, col))
					if got[i*stride+j] != want {
						t.Fatalf("at (%d,%d) got %v, want %v", i, j, got[i*stride+j], want)
					}
				}
			}
		})
	}
}
