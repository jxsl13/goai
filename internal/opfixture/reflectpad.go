package opfixture

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CheckReflectPad2D checks asymmetric reflection on a strided NCHW view
// with a nonzero offset, including all four corners and separate planes.
func CheckReflectPad2D(t testing.TB, be backend.Backend, dtype tensor.Dtype) {
	t.Helper()
	if _, ok := be.Kernel(backend.OpReflectPad2D, dtype); !ok {
		t.Fatalf("%s has no %v reflection kernel", be.Name(), dtype)
	}
	stored := make([]float64, 3*2*4*3)
	for plane := range 6 {
		for x := range 4 {
			for y := range 3 {
				stored[(plane*4+x)*3+y] = float64(100*plane + 4*y + x)
			}
		}
	}
	x, err := tensor.FromFloat64(tensor.Shape{3, 2, 4, 3}, stored).Cast(dtype).Slice(0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	x, err = x.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	pads := backend.ReflectPad2DAttrs{Left: 2, Right: 1, Top: 1, Bottom: 2}
	ctx := backend.NewContext().WithBackend(be)
	out, err := backend.Execute(ctx, backend.OpReflectPad2D, []*tensor.Tensor{x}, pads)
	if err != nil {
		t.Fatal(err)
	}
	y := out[0].Contiguous().Cast(tensor.F64)
	if !y.Shape().Equal(tensor.Shape{2, 2, 6, 7}) {
		t.Fatalf("shape %v", y.Shape())
	}
	got := y.Storage().F64()
	rows := [...]int{1, 0, 1, 2, 1, 0}
	cols := [...]int{2, 1, 0, 1, 2, 3, 2}
	for plane := range 4 {
		for oy, iy := range rows {
			for ox, ix := range cols {
				index := (plane*len(rows)+oy)*len(cols) + ox
				want := float64(100*(plane+2) + 4*iy + ix)
				if got[index] != want {
					t.Fatalf("%s: element %d = %g, want %g", be.Name(), index, got[index], want)
				}
			}
		}
	}
}
