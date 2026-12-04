package backend

import (
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCopyIntoOutputViews(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64, tensor.F16, tensor.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			from, to := tensor.New(dt, tensor.Shape{4}), tensor.New(dt, tensor.Shape{4})
			for i := range 4 {
				from.SetF64(float64(i+1), i)
				to.SetF64(-1, i)
			}
			src, err := from.Slice(0, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			dst, err := to.Slice(0, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			if err := copyIntoOutputs([]*tensor.Tensor{dst}, []*tensor.Tensor{src}); err != nil {
				t.Fatal(err)
			}
			for i, want := range []float64{1, 2, -1, -1} {
				if got := to.AtF64(i); got != want {
					t.Fatalf("element %d = %g, want %g", i, got, want)
				}
			}
		})
	}
}

func TestCopyIntoMultipleOutputs(t *testing.T) {
	a := tensor.FromFloat64(tensor.Shape{1}, []float64{1})
	b := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
	if err := copyIntoOutputs([]*tensor.Tensor{a, nil}, []*tensor.Tensor{b, a}); err == nil || a.AtF64(0) != 1 {
		t.Fatalf("invalid second output: error %v and first destination %g", err, a.AtF64(0))
	}
	if err := copyIntoOutputs([]*tensor.Tensor{a, b}, []*tensor.Tensor{b, a}); err != nil {
		t.Fatal(err)
	}
	if a.AtF64(0) != 2 || b.AtF64(0) != 1 {
		t.Fatalf("aliased results: got %g and %g, want 2 and 1", a.AtF64(0), b.AtF64(0))
	}
}
