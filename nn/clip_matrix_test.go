package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestClipGradMatrix(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(dt.String(), func(t *testing.T) {
			for _, tc := range []struct {
				rows, cols int
				transpose  bool
			}{{517, 513, true}, {8201, 7, true}, {35, 131, false}, {3, 2, true}} {
				raw := tensor.New(dt, tensor.Shape{tc.rows, tc.cols + 2})
				g, err := raw.Slice(1, 1, 1+tc.cols)
				if err != nil {
					t.Fatal(err)
				}
				if tc.transpose {
					g, err = g.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				rows, cols := g.Shape()[0], g.Shape()[1]
				head := tensor.New(tensor.F64, tensor.Shape{1})
				head.SetF64(1.25, 0)
				sum := 1.25 * 1.25
				for r := range rows {
					for c := range cols {
						g.SetF64(math.Ldexp(float64((r*cols+c)%251-125)/257, (r+c)%25-12), r, c)
						v := g.AtF64(r, c)
						sum += v * v
					}
				}
				grad := func(p *tensor.Tensor) *tensor.Tensor { return p }
				clip, norm := nn.ClipGradNorm([]*tensor.Tensor{head, g}, grad, 0.75)
				if norm != math.Sqrt(sum) {
					t.Fatalf("%v norm %.17g want %.17g", g.Shape(), norm, math.Sqrt(sum))
				}
				first := clip(g)
				old := first.AtF64(0, 0)
				g.SetF64(math.Copysign(0, -1), 0, 0)
				got := clip(g)
				if first.AtF64(0, 0) != old || got.Storage() == g.Storage() || !got.IsContiguous() || got.Dtype() != dt || !got.Shape().Equal(g.Shape()) {
					t.Fatal("expected independent contiguous gradients")
				}
				want := tensor.New(dt, g.Shape())
				scale := 0.75 / norm
				for r := range rows {
					for c := range cols {
						want.SetF64(g.AtF64(r, c)*scale, r, c)
						if math.Float64bits(got.AtF64(r, c)) != math.Float64bits(want.AtF64(r, c)) {
							t.Fatalf("%v mismatch at %d,%d", g.Shape(), r, c)
						}
					}
				}
			}
		})
	}
}

func TestClipGradHalfOrder(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		head := tensor.New(tensor.F64, tensor.Shape{1})
		head.SetF64(1<<27, 0)
		tail := tensor.Ones(dt, tensor.Shape{513, 515})
		view, err := tail.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, g := range []*tensor.Tensor{tail, view} {
			clip, norm := nn.ClipGradNorm([]*tensor.Tensor{head, g}, func(p *tensor.Tensor) *tensor.Tensor { return p }, 1<<27)
			if norm != 1<<27 || clip(g) != g {
				t.Fatalf("%v changed the clipping threshold", dt)
			}
			g.SetF64(math.NaN(), 1, 1)
			clip, norm = nn.ClipGradNorm([]*tensor.Tensor{g}, func(p *tensor.Tensor) *tensor.Tensor { return p }, 1)
			if !math.IsNaN(norm) || clip(g) != g {
				t.Fatal("expected NaN and original gradient")
			}
			g.SetF64(1, 1, 1)
		}
	}
}
