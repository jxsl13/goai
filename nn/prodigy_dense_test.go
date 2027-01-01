package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A transposed parameter forces scalar reads and writes. Compare every
// coordinate and the global estimator through changing and missing gradients.
func TestProdigyMixedState(t *testing.T) {
	for _, safeguard := range []bool{false, true} {
		var params, refs, gradients []*tensor.Tensor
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
			ref := transposed(tc.p)
			g := tensor.New(tc.g, p.Shape())
			if tc.transpose {
				g = transposed(tc.g)
			}
			for j := range tc.rows {
				for k := range tc.cols {
					val := math.Sin(float64(j*tc.cols+k+i)) * .3
					p.SetF64(val, j, k)
					ref.SetF64(val, j, k)
					g.SetF64(math.Cos(float64(j+k+i))*.07, j, k)
				}
			}
			params = append(params, p)
			refs = append(refs, ref)
			gradients = append(gradients, g)
		}
		opts := []ProdigyOption{WithProdigyD0(.002), WithProdigyDCoef(20), WithProdigyWeightDecay(.03), WithProdigyGrowthRate(1.13), WithProdigyBiasCorrection(true), WithProdigySafeguardWarmup(safeguard)}
		fast, slow := NewProdigy(params, opts...), NewProdigy(refs, opts...)
		for step := range 8 {
			for _, o := range []*Prodigy{fast, slow} {
				o.LR = .5 + float64(step)*.05
				i := 0
				err := o.Step(func(p *tensor.Tensor) *tensor.Tensor {
					j := i
					i++
					if step == 0 || step == 4 && j == 1 {
						return nil
					}
					if step == 3 {
						return tensor.ZerosLike(gradients[j])
					}
					return gradients[j]
				})
				if err != nil {
					t.Fatal(err)
				}
			}
			if fast.k != slow.k || fast.d != slow.d || fast.dMax != slow.dMax || fast.rNum != slow.rNum {
				t.Fatalf("step %d estimator mismatch: d=%g/%g numerator=%g/%g", step, fast.d, slow.d, fast.rNum, slow.rNum)
			}
			for i, p := range params {
				for j := range p.Numel() {
					for _, pair := range [][2]float64{{fast.p0[i][j], slow.p0[i][j]}, {fast.m[i][j], slow.m[i][j]}, {fast.v[i][j], slow.v[i][j]}, {fast.s[i][j], slow.s[i][j]}} {
						if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
							t.Fatalf("step %d parameter %d index %d state %g want %g", step, i, j, pair[0], pair[1])
						}
					}
					row, col := j/p.Shape()[1], j%p.Shape()[1]
					if math.Float64bits(p.AtF64(row, col)) != math.Float64bits(refs[i].AtF64(row, col)) {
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
