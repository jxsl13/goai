package hostmoe

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestRoutedCombineRepeatedIndices(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		matrix := func(r, c int, v ...float64) *tensor.Tensor { return tensor.FromFloat64(tensor.Shape{r, c}, v).Cast(dt) }
		w := matrix(2, 2, 0.25, 0.75, 0, 1)
		ids := tensor.FromFloat64(tensor.Shape{4}, []float64{0, 3, 1, 0})
		a := matrix(2, 2, 4, 8, -2, 7)
		b := matrix(2, 2, 8, 2, 4, 4)
		in := []*tensor.Tensor{w, ids, a, b}
		y, err := Combine(in)
		if err != nil {
			t.Fatal(err)
		}
		seed := matrix(2, 2, 2, -1, 3, 4)
		g, err := CombineGrad(in, seed)
		if err != nil {
			t.Fatal(err)
		}
		if len(g) != 4 || g[1] != nil {
			t.Fatal("indices should be frozen")
		}
		for i, tc := range []struct{ got, want *tensor.Tensor }{
			{y[0], matrix(2, 2, 8, 4.5, -2, 7)},
			{g[0], matrix(2, 2, 4, 14, 0, 22)},
			{g[2], matrix(2, 2, 0.5, -0.25, 3, 4)},
			{g[3], matrix(2, 2, 1.5, -0.75, 0.5, -0.25)},
		} {
			if tc.got.Dtype() != dt || !tc.got.Shape().Equal(tc.want.Shape()) {
				t.Fatal("unexpected output metadata")
			}
			for j := range 4 {
				if tc.got.AtF64(j/2, j%2) != tc.want.AtF64(j/2, j%2) {
					t.Fatalf("%v output %d element %d got %g want %g", dt, i, j, tc.got.AtF64(j/2, j%2), tc.want.AtF64(j/2, j%2))
				}
			}
		}
	}
}

func TestRoutedCombineGuards(t *testing.T) {
	w := tensor.Ones(tensor.F32, tensor.Shape{2, 2})
	ids := tensor.Ones(tensor.F64, tensor.Shape{2})
	in := []*tensor.Tensor{w, ids, w}
	if _, err := CombineGrad(in, ids); err == nil {
		t.Fatal("wrong cotangent shape")
	}
	for _, bad := range [][]*tensor.Tensor{{w, ids}, {w, ids, w, w}, {w, ids, w.Cast(tensor.F64)}, {w, ids.Cast(tensor.F32), w}, {w, ids, tensor.Ones(tensor.F32, tensor.Shape{1, 2})}} {
		if _, err := Combine(bad); err == nil {
			t.Fatal("invalid input accepted")
		}
	}
	for _, v := range []float64{-1, 0.5, 4, math.Inf(1), math.NaN()} {
		ids.SetF64(v, 1)
		if _, err := Combine(in); err == nil {
			t.Fatalf("invalid index %g accepted", v)
		}
		if _, err := CombineGrad(in, w); err == nil {
			t.Fatalf("invalid backward index %g accepted", v)
		}
	}
}
