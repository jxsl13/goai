package autograd

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestDivBroadcastGrad(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, tc := range []struct {
			full, small tensor.Shape
			view        string
		}{
			{tensor.Shape{5, 7, 9}, tensor.Shape{5, 7, 1}, ""},
			{tensor.Shape{5, 7, 9}, tensor.Shape{1, 7, 1}, ""},
			{tensor.Shape{5, 7, 9}, tensor.Shape{7, 9}, ""},
			{tensor.Shape{5, 7, 9}, tensor.Shape{9}, ""},
			{tensor.Shape{5, 7, 9}, tensor.Shape{}, ""},
			{tensor.Shape{5, 7, 9}, tensor.Shape{5, 1, 9}, "gap"},
			{tensor.Shape{7, 7}, tensor.Shape{7, 1}, "transpose"},
			{tensor.Shape{7, 9}, tensor.Shape{7, 1}, "offset"},
			{tensor.Shape{7, 9}, tensor.Shape{7, 1}, "special"},
			{tensor.Shape{257, 129}, tensor.Shape{257, 1}, ""},
			{tensor.Shape{257, 129}, tensor.Shape{129}, ""},
		} {
			makeInput := func(shape tensor.Shape, shift int) *tensor.Tensor {
				x := tensor.New(dt, shape)
				if tc.view == "offset" {
					s := append(tensor.Shape(nil), shape...)
					s[0] += 2
					var err error
					x, err = tensor.New(dt, s).Slice(0, 1, s[0]-1)
					if err != nil {
						t.Fatal(err)
					}
				}
				for i := range x.Numel() {
					v := float64((i*71+shift)%251-125) / 257
					if tc.view == "special" {
						v = []float64{math.Copysign(0, -1), 0, 1, -1, math.Inf(1), math.Inf(-1), math.NaN()}[(i+shift)%7]
					}
					x.SetF64(v, tensor.Unravel(i, shape)...)
				}
				return x
			}
			a, b, g := makeInput(tc.full, 1), makeInput(tc.small, 3), makeInput(tc.full, 9)
			if tc.view == "transpose" {
				var err error
				a, err = a.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
			}
			for swap := range 2 {
				if swap == 1 {
					a, b = b, a
				}
				got, err := vjps[backend.OpDiv](nil, []*tensor.Tensor{a, b}, nil, nil, g)
				if err != nil {
					t.Fatal(err)
				}
				da, db := tensor.New(dt, a.Shape()), tensor.New(dt, b.Shape())
				ac, bc := make([]int, a.Ndim()), make([]int, b.Ndim())
				for i := range g.Numel() {
					oc := tensor.Unravel(i, g.Shape())
					backend.BroadcastCoords(ac, oc, a.Shape(), g.Ndim()-a.Ndim())
					backend.BroadcastCoords(bc, oc, b.Shape(), g.Ndim()-b.Ndim())
					av, bv, gv := a.AtF64(ac...), b.AtF64(bc...), g.AtF64(oc...)
					da.SetF64(da.AtF64(ac...)+gv/bv, ac...)
					db.SetF64(db.AtF64(bc...)-gv*av/(bv*bv), bc...)
				}
				for k, want := range []*tensor.Tensor{da, db} {
					if !got[k].Shape().Equal(want.Shape()) || got[k].Dtype() != dt {
						t.Fatal("gradient metadata")
					}
					for i := range want.Numel() {
						coord := tensor.Unravel(i, want.Shape())
						x, y := got[k].AtF64(coord...), want.AtF64(coord...)
						if math.Float64bits(x) != math.Float64bits(y) && !(math.IsNaN(x) && math.IsNaN(y)) {
							t.Fatalf("%v %v swap=%d grad=%d at %v got %g want %g", dt, tc, swap, k, coord, x, y)
						}
					}
				}
			}
		}
	}
}
