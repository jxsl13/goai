package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestDSASelectedAttentionMatchesDenseMask(t *testing.T) {
	const seq, heads, dk = 37, 2, 3
	const dim = heads * dk
	qi := tensor.Full(tensor.F64, tensor.Shape{seq, 1}, 1)
	ki := tensor.New(tensor.F64, qi.Shape())
	for i := range seq {
		ki.SetF64(float64(i+1), i, 0)
	}
	for _, test := range []string{"finite", "nonfinite scores", "masked nonfinite value", "signed zeros"} {
		t.Run(test, func(t *testing.T) {
			q := tensor.New(tensor.F64, tensor.Shape{seq, dim})
			k := tensor.New(tensor.F64, q.Shape())
			v := tensor.New(tensor.F64, q.Shape())
			for j := range q.Numel() {
				q.Storage().F64()[j] = math.Sin(float64(j) * .7)
				k.Storage().F64()[j] = math.Cos(float64(j) * .3)
				v.Storage().F64()[j] = float64(j - 7)
			}
			switch test {
			case "nonfinite scores":
				k.SetF64(math.Inf(1), 5, 0)
				q.SetF64(math.NaN(), 7, dk)
			case "masked nonfinite value":
				v.SetF64(math.Float64frombits(0xfff8000000000034), 0, 1)
				v.SetF64(math.Inf(1), 1, dk)
			case "signed zeros":
				for i := range seq {
					v.SetF64(math.Copysign(0, -1), i, 0)
					v.SetF64(-math.SmallestNonzeroFloat64, i, 1)
				}
			}
			for _, top := range []int{1, 2, 4, seq} {
				got, err := DSAAttention(q, k, v, qi, ki, []float64{1}, heads, top, 0.5)
				if err != nil {
					t.Fatal(err)
				}
				want := tensor.New(tensor.F64, q.Shape())
				scores := make([]float64, seq)
				for i := range seq {
					// Strictly increasing index scores select the most recent visible positions.
					keep := func(j int) bool { return j > i-top }
					for h := range heads {
						off := h * dk
						attendMask(q.Storage().F64()[i*dim+off:][:dk], k, v, want, i, off, dk, .5, scores, keep)
					}
				}
				for i, val := range want.Storage().F64() {
					if g, w := math.Float64bits(got.Storage().F64()[i]), math.Float64bits(val); g != w {
						t.Fatalf("top=%d element %d got %x want %x", top, i, g, w)
					}
				}
			}
		})
	}
}
