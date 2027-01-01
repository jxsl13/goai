package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A transposed rank-three view forces scalar reads and writes. Compare every
// coordinate and the global estimator through changing and missing gradients.
func TestDAdaptAdamMixedState(t *testing.T) {
	for _, bias := range []bool{false, true} {
		var params, refs, refGrad, gradients []*tensor.Tensor
		for i, tc := range []struct {
			p, g       tensor.Dtype
			rows, cols int
			transpose  bool
		}{
			{tensor.BF16, tensor.F16, 513, 517, false},
			{tensor.F32, tensor.BF16, 9, 2051, true},
			{tensor.F64, tensor.F16, 7, 1031, false},
			{tensor.F16, tensor.F64, 5, 2039, true},
			{tensor.F32, tensor.F32, 11, 67, true},
		} {
			transposed := func(dt tensor.Dtype) *tensor.Tensor {
				x, err := tensor.New(dt, tensor.Shape{tc.cols, tc.rows}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			raw := tensor.New(tc.p, tensor.Shape{tc.rows + 2, tc.cols})
			raw.SetF64(17, 0, 0)
			raw.SetF64(-9, tc.rows+1, 0)
			p, err := raw.Slice(0, 1, tc.rows+1)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if raw.AtF64(0, 0) != 17 || raw.AtF64(tc.rows+1, 0) != -9 {
					t.Fatal("overwrote padding")
				}
			})
			scalar := func(dt tensor.Dtype) *tensor.Tensor {
				x, err := tensor.New(dt, tensor.Shape{tc.cols, tc.rows, 1}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			ref, rg := scalar(tc.p), scalar(tc.g)
			g := tensor.New(tc.g, p.Shape())
			if tc.transpose {
				g = transposed(tc.g)
			}
			for j := range tc.rows {
				for k := range tc.cols {
					val := math.Sin(float64(j*tc.cols+k+i)) * .3
					p.SetF64(val, j, k)
					ref.SetF64(val, j, k, 0)
					gv := math.Cos(float64(j+k+i)) * .07
					g.SetF64(gv, j, k)
					rg.SetF64(gv, j, k, 0)
				}
			}
			params = append(params, p)
			refGrad = append(refGrad, rg)
			refs = append(refs, ref)
			gradients = append(gradients, g)
		}
		opts := []DAdaptAdamOption{WithDAdaptD0(.002), WithDAdaptWeightDecay(.03), WithDAdaptGrowthRate(1.13), WithDAdaptBiasCorrection(bias)}
		fast, slow := NewDAdaptAdam(params, opts...), NewDAdaptAdam(refs, opts...)
		for step := range 8 {
			for _, o := range []*DAdaptAdam{fast, slow} {
				o.LR = 3 + float64(step)*.05
				gs := gradients
				if o == slow {
					gs = refGrad
				}
				i := 0
				err := o.Step(func(p *tensor.Tensor) *tensor.Tensor {
					j := i
					i++
					if step == 0 || step == 4 && j == 1 {
						return nil
					}
					if step == 3 {
						return tensor.ZerosLike(gs[j])
					}
					return gs[j]
				})
				if err != nil {
					t.Fatal(err)
				}
			}
			if fast.k != slow.k || fast.d != slow.d || fast.rNum != slow.rNum {
				t.Fatalf("step %d estimator mismatch: d=%g/%g numerator=%g/%g", step, fast.d, slow.d, fast.rNum, slow.rNum)
			}
			for i, p := range params {
				for j := range p.Numel() {
					for _, pair := range [][2]float64{{fast.m[i][j], slow.m[i][j]}, {fast.v[i][j], slow.v[i][j]}, {fast.s[i][j], slow.s[i][j]}} {
						if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
							t.Fatalf("step %d parameter %d index %d state %g want %g", step, i, j, pair[0], pair[1])
						}
					}
					row, col := j/p.Shape()[1], j%p.Shape()[1]
					if math.Float64bits(p.AtF64(row, col)) != math.Float64bits(refs[i].AtF64(row, col, 0)) {
						t.Fatalf("step %d parameter %d index %d differs", step, i, j)
					}
				}
			}
		}
		if fast.d <= fast.D0 {
			t.Fatal("distance estimate never grew")
		}
	}
}
