package hostmoe

import (
	"errors"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestDecodeExpertProductOrdering(t *testing.T) {
	negativeZero := math.Float32frombits(0x80000000)
	work := []decodeExpert{
		{weight: 1, output: tensor.FromFloat32(tensor.Shape{1, 3}, []float32{negativeZero, 1e20, 1e20})},
		{weight: 1, output: tensor.FromFloat32(tensor.Shape{1, 3}, []float32{negativeZero, 1, -1e20})},
		{weight: 1, output: tensor.FromFloat32(tensor.Shape{1, 3}, []float32{negativeZero, -1e20, 1})},
	}
	y := combineDecodeExperts(work[:1])
	if math.Float32bits(y.Storage().F32()[0]) != 0x80000000 {
		t.Fatal("top-1 lost a negative zero")
	}
	y = combineDecodeExperts(work)
	for i, want := range []float32{negativeZero, 0, 1} {
		if math.Float32bits(y.Storage().F32()[i]) != math.Float32bits(want) {
			t.Fatalf("column %d: got %g want %g", i, y.Storage().F32()[i], want)
		}
	}
}

// A later projection failure must be returned before the first result is
// reused as the destination.
func TestDecodeRowProjectionFailure(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{1, 1})
	first := tensor.FromFloat32(tensor.Shape{1, 1}, []float32{8})
	failure := errors.New("projection failed")
	result, err := DecodeRow(x, []int{2, 1}, []float64{.25, .5}, true, func(id int, in *tensor.Tensor) (*tensor.Tensor, error) {
		if id == 2 {
			return nil, failure
		}
		return first, nil
	})
	if err != failure || result != nil || first.Storage().F32()[0] != 8 {
		t.Fatal("failed projection partially combined outputs", err)
	}
}
