package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Check both the weights observed by the second evaluation and the
// restored weights. Rounding can hide an ascent error after subtraction.
func TestSAMMixedAscentAndRestore(t *testing.T) {
	var ps, refs, gs []*tensor.Tensor
	var pert, adv [][]float64
	for _, tc := range []struct {
		p, g       tensor.Dtype
		rows, cols int
		trans      bool
	}{
		{tensor.F64, tensor.BF16, 7, 1031, false},
		{tensor.F16, tensor.BF16, 257, 1031, false},
		{tensor.BF16, tensor.F32, 257, 1031, true},
		{tensor.F32, tensor.F16, 17, 137, true},
		{tensor.F64, tensor.F64, 5, 129, true},
		{tensor.F32, tensor.F32, 3, 111, false},
	} {
		shape := tensor.Shape{tc.rows, tc.cols}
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
		ref, g := tensor.New(tc.p, shape), tensor.New(tc.g, shape)
		if tc.trans {
			g = mustTransposedView(t, tc.g, shape)
		}
		for i := range p.Numel() {
			r, c := i/tc.cols, i%tc.cols
			x := math.Sin(float64(i) * .07)
			p.SetF64(x, r, c)
			ref.SetF64(x, r, c)
			g.SetF64(math.Cos(float64(i)*.37)/7, r, c)
		}
		ps = append(ps, p)
		refs = append(refs, ref)
		gs = append(gs, g)
		pert = append(pert, make([]float64, p.Numel()))
		adv = append(adv, make([]float64, p.Numel()))
	}
	sam := nn.NewSAM(ps, samNoopBase{}, nn.WithSAMRho(.73))
	for step := range 3 {
		for _, oracle := range []bool{true, false} {
			params := ps
			if oracle {
				params = refs
			}
			calls, reads := 0, 0
			grads := func() (nn.GradFn, error) {
				calls++
				if calls == 2 {
					for j, p := range params {
						cols := p.Shape()[1]
						for k := range p.Numel() {
							x := p.AtF64(k/cols, k%cols)
							if oracle {
								adv[j][k] = x
							} else if math.Float64bits(x) != math.Float64bits(adv[j][k]) {
								t.Fatalf("step %d ascent param %d index %d got %x want %x", step, j, k, x, adv[j][k])
							}
						}
					}
				}
				return func(p *tensor.Tensor) *tensor.Tensor {
					j := reads
					reads++
					if j >= len(params) || p != params[j] {
						t.Fatal("first gradient read out of order")
					}
					if step == 1 && j == 1 || step == 2 {
						return nil
					}
					return gs[j]
				}, nil
			}
			var err error
			if oracle {
				err = samStepSlow(params, samNoopBase{}, sam.Rho, sam.Eps, pert, grads)
			} else {
				err = sam.Step(grads)
			}
			if err != nil || calls != 2 || reads != len(params) {
				t.Fatalf("calls=%d reads=%d err=%v", calls, reads, err)
			}
		}
		for j, p := range ps {
			cols := p.Shape()[1]
			for k := range p.Numel() {
				r, c := k/cols, k%cols
				if math.Float64bits(p.AtF64(r, c)) != math.Float64bits(refs[j].AtF64(r, c)) {
					t.Fatalf("step %d restore param %d index %d", step, j, k)
				}
			}
		}
	}
}
