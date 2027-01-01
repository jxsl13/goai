package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSophiaMixedTrajectory(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(fmt.Sprint(dt), func(t *testing.T) {
			const rows, cols = 257, 1031
			raw := tensor.New(dt, tensor.Shape{rows + 2, cols})
			raw.SetF64(17, 0, 0)
			raw.SetF64(-9, rows+1, 0)
			p, err := raw.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			ref := tensor.New(dt, p.Shape())
			for i := range rows {
				for j := range cols {
					val := float64((i*cols+j)%251-125) / 256
					p.SetF64(val, i, j)
					ref.SetF64(val, i, j)
				}
			}
			o := NewSophia([]*tensor.Tensor{p}, .003, WithSophiaBetas(.83, .91), WithSophiaWeightDecay(.07))
			h, m := make([]float64, p.Numel()), make([]float64, p.Numel())
			for step, gd := range []tensor.Dtype{tensor.F64, tensor.F16, tensor.F32, tensor.BF16, dt} {
				makeInput := func() *tensor.Tensor {
					if step%2 == 0 {
						return tensor.New(gd, p.Shape())
					}
					view, err := tensor.New(gd, tensor.Shape{cols, rows}).Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
					return view
				}
				grad, hess := makeInput(), makeInput()
				for k := range m {
					i, j := k/cols, k%cols
					grad.SetF64(float64((k+step)%239-119)/1024, i, j)
					hess.SetF64(float64(k%127-8)/4, i, j)
				}
				refresh := step != 2
				if refresh {
					if err := o.UpdateHessian(func(*tensor.Tensor) *tensor.Tensor { return hess }); err != nil {
						t.Fatal(err)
					}
				}
				if err := o.Step(func(*tensor.Tensor) *tensor.Tensor { return grad }); err != nil {
					t.Fatal(err)
				}
				for k := range m {
					i, j := k/cols, k%cols
					if refresh {
						h[k] = o.Beta2*h[k] + float64((1-o.Beta2)*hess.AtF64(i, j))
					}
					m[k] = float64(o.Beta1*m[k]) + (1-o.Beta1)*grad.AtF64(i, j)
					ratio := m[k] / math.Max(o.Gamma*h[k], o.Eps)
					want := ref.AtF64(i, j)*(1-o.LR*o.WeightDecay) - o.LR*clampf(ratio, 1)
					ref.SetF64(want, i, j)
					if math.Float64bits(o.h[0][k]) != math.Float64bits(h[k]) || math.Float64bits(o.m[0][k]) != math.Float64bits(m[k]) || math.Float64bits(p.AtF64(i, j)) != math.Float64bits(ref.AtF64(i, j)) {
						t.Fatalf("step %d index %d got h,m,p %g %g %g want %g %g %g", step, k, o.h[0][k], o.m[0][k], p.AtF64(i, j), h[k], m[k], ref.AtF64(i, j))
					}
				}
			}
			if raw.AtF64(0, 0) != 17 || raw.AtF64(rows+1, 0) != -9 {
				t.Fatal("overwrote padding")
			}
		})
	}
}

func TestSophiaExceptionalFloor(t *testing.T) {
	for _, eps := range []float64{1e-12, 0, math.Copysign(0, -1), -1, math.Inf(1), math.NaN()} {
		p := tensor.FromFloat64(tensor.Shape{5}, []float64{.1, .2, .3, .4, .5})
		g := tensor.FromFloat64(p.Shape(), []float64{0, -1, 1, 0, 1})
		o := NewSophia([]*tensor.Tensor{p}, .1, WithSophiaEps(eps))
		copy(o.h[0], []float64{math.Inf(1), math.Inf(-1), math.NaN(), 0, 1})
		if err := o.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
		for i, val := range p.Storage().F64() {
			ratio := o.m[0][i] / math.Max(o.Gamma*o.h[0][i], eps)
			want := float64(i+1)/10 - o.LR*clampf(ratio, 1)
			if val != want && !(math.IsNaN(val) && math.IsNaN(want)) {
				t.Fatalf("eps=%g index %d got %g want %g", eps, i, val, want)
			}
		}
	}
}
