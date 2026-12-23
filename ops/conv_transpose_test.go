package ops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/ops"
	"github.com/jxsl13/goai/tensor"
)

func TestConvTranspose2DCPUParity(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	opfixture.CheckConvTranspose2D(t, cpu, tensor.F32, 2e-6)
	opfixture.CheckConvTranspose2D(t, cpu, tensor.F64, 1e-13)
}

func TestConvTranspose2DValidation(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{1, 2, 3, 2})
	w := tensor.New(tensor.F32, tensor.Shape{2, 1, 2, 2})
	for _, a := range []backend.ConvTranspose2DAttrs{{Groups: 3}, {PadH: -1}, {OutputPadH: 1}, {PadW: 4}, {StrideH: math.MaxInt}} {
		if _, err := ops.ConvTranspose2D(x, w, nil, a); err == nil {
			t.Fatalf("accepted invalid geometry %+v", a)
		}
	}
	bias := tensor.New(tensor.F32, tensor.Shape{2})
	if _, err := ops.ConvTranspose2D(x, w, bias, backend.ConvTranspose2DAttrs{}); err == nil {
		t.Fatal("accepted wrong bias size")
	}
}

func TestConvTranspose2DNonfiniteWeightOutsideInput(t *testing.T) {
	x := tensor.WrapFloat32(tensor.Shape{1, 1, 1, 1}, []float32{2})
	w := tensor.WrapFloat32(tensor.Shape{1, 1, 3, 3}, []float32{float32(math.Inf(1)), 0, 0, 0, 3, 0, 0, 0, 0})
	y, err := ops.ConvTranspose2D(x, w, nil, backend.ConvTranspose2DAttrs{PadH: 1, PadW: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := y.Storage().F32()[0]; got != 6 {
		t.Fatalf("center = %g, want 6", got)
	}
}

func ExampleConvTranspose2D() {
	x := tensor.FromFloat64(tensor.Shape{1, 1, 2, 2}, []float64{1, 2, 3, 4})
	w := tensor.FromFloat64(tensor.Shape{1, 1, 2, 2}, []float64{1, 2, 3, 4})
	y, _ := ops.ConvTranspose2D(x, w, nil, backend.ConvTranspose2DAttrs{StrideH: 2, StrideW: 2})
	fmt.Println(y.Shape(), y.Storage().F64())
	// Output: (1, 1, 4, 4) [1 2 2 4 3 4 6 8 3 6 4 8 9 12 12 16]
}
