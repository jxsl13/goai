package spatialpad

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestNearestUpsampleCopiesNonfiniteAndSignedZero(t *testing.T) {
	x := tensor.New(tensor.F64, tensor.Shape{1, 1, 1, 2})
	copy(x.Storage().F64(), []float64{math.Inf(1), math.Copysign(0, -1)})
	attrs := backend.UpsampleAttrs{OutH: 1, OutW: 4, Mode: backend.UpsampleNearest}
	y, err := Upsample(x, attrs, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{math.Inf(1), math.Inf(1), math.Copysign(0, -1), math.Copysign(0, -1)} {
		if got := y.Storage().F64()[i]; math.Float64bits(got) != math.Float64bits(want) {
			t.Errorf("output %d = %v, want %v", i, got, want)
		}
	}

	copy(y.Storage().F64(), []float64{math.Inf(1), 2, 3, 4})
	grad, err := UpsampleGrad(y, 1, 2, attrs, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{math.Inf(1), 7} {
		if got := grad.Storage().F64()[i]; got != want {
			t.Errorf("gradient %d = %v, want %v", i, got, want)
		}
	}
}
