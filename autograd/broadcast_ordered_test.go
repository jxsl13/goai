package autograd

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestBroadcastOrdered(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, tc := range []struct{ out, in tensor.Shape }{
			{tensor.Shape{1025, 512}, tensor.Shape{512}},
			{tensor.Shape{4097, 16}, tensor.Shape{1, 16}},
			{tensor.Shape{1025, 517}, tensor.Shape{517}},
			{tensor.Shape{5, 17, 33}, tensor.Shape{1, 1, 33}},
			{tensor.Shape{17, 3, 7}, tensor.Shape{3, 7}},
			{tensor.Shape{4, 5, 7}, tensor.Shape{1, 5, 1}},
			{tensor.Shape{77, 8}, tensor.Shape{}},
			{tensor.Shape{9, 7}, tensor.Shape{7}},
			{tensor.Shape{0, 16}, tensor.Shape{16}},
		} {
			shape := tc.out.Clone()
			shape[0]++
			raw := tensor.Randn(dt, 137, shape)
			g, err := raw.Slice(0, 1, shape[0])
			if err != nil {
				t.Fatal(err)
			}
			for _, special := range []bool{false, true} {
				if special && g.Numel() > 2 {
					g.SetF64(math.NaN(), tensor.Unravel(1, g.Shape())...)
					g.SetF64(math.Inf(-1), tensor.Unravel(2, g.Shape())...)
				}
				want := tensor.New(dt, tc.in)
				dst := make([]int, len(tc.in))
				for j := range g.Numel() {
					src := tensor.Unravel(j, g.Shape())
					backend.BroadcastCoords(dst, src, tc.in, len(tc.out)-len(tc.in))
					want.SetF64(want.AtF64(dst...)+g.AtF64(src...), dst...)
				}
				got := bcastReduce(g, tc.in)
				for i := range want.Numel() {
					idx := tensor.Unravel(i, tc.in)
					a, b := math.Float64bits(got.AtF64(idx...)), math.Float64bits(want.AtF64(idx...))
					if a != b {
						t.Fatalf("%v %v to %v special=%v at %d got %x want %x", dt, tc.out, tc.in, special, i, a, b)
					}
				}
			}
		}
	}
}
