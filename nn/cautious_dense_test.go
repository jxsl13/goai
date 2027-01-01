package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCautiousMixedTrajectory(t *testing.T) {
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
			ref := tensor.Ones(dt, p.Shape())
			for i := range rows {
				for j := range cols {
					p.SetF64(1, i, j)
				}
			}
			o := NewCautiousAdamW([]*tensor.Tensor{p}, .003, WithCautiousBetas(.83, .97), WithCautiousWeightDecay(.07))
			n := p.Numel()
			m, v, updates, values := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
			for step, gd := range []tensor.Dtype{tensor.F64, tensor.F16, tensor.F32, tensor.BF16, dt} {
				g := tensor.New(gd, p.Shape())
				if step%2 == 1 {
					g, err = tensor.New(gd, tensor.Shape{cols, rows}).Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				ic1, ic2 := 1/(1-math.Pow(o.Beta1, float64(step+1))), 1/(1-math.Pow(o.Beta2, float64(step+1)))
				for i := range n {
					val := float64((i+step*17)%239-119) / 1024
					if step == 0 {
						val = 0
					}
					if step == 1 && i != n-1 {
						val = 0
					}
					g.SetF64(val, i/cols, i%cols)
					gv := g.AtF64(i/cols, i%cols)
					values[i] = gv
					m[i] = o.Beta1*m[i] + float64((1-o.Beta1)*gv)
					v[i] = o.Beta2*v[i] + float64((1-o.Beta2)*gv*gv)
					updates[i] = o.LR * (m[i] * ic1) / (math.Sqrt(v[i]*ic2) + o.Eps)
				}
				// Count with the public mask independently of the fused worker sums.
				kept := CautiousMask(updates, values)
				if step < 2 && kept != step {
					t.Fatalf("step %d kept %d", step, kept)
				}
				if err := o.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					t.Fatal(err)
				}
				count := 0
				scale := float64(n) / math.Max(float64(kept), 1e-3*float64(n))
				for k, u := range o.uScr {
					if u != 0 {
						count++
					}
					if m[k] != o.m[0][k] || v[k] != o.v[0][k] || u*scale != updates[k] {
						t.Fatalf("step %d state %d differs", step, k)
					}
					i, j := k/cols, k%cols
					// Keep the original single expression for decay and scaled subtraction.
					ref.SetF64(ref.AtF64(i, j)*(1-o.LR*o.WeightDecay)-u*scale, i, j)
					if p.AtF64(i, j) != ref.AtF64(i, j) {
						t.Fatalf("step %d weight %d got %g want %g", step, k, p.AtF64(i, j), ref.AtF64(i, j))
					}
				}
				if kept != count {
					t.Fatalf("step %d kept %d want %d", step, count, kept)
				}
			}
			if raw.AtF64(0, 0) != 17 || raw.AtF64(rows+1, 0) != -9 {
				t.Fatal("overwrote padding")
			}
		})
	}
}

func TestCautiousAliasedGradient(t *testing.T) {
	const n = 1 << 16
	data := make([]float32, n+1)
	for i := range data {
		data[i] = float32(i%17 - 8)
	}
	p := tensor.WrapFloat32(tensor.Shape{n}, data[1:])
	g := tensor.WrapFloat32(tensor.Shape{n}, data[:n])
	ref := tensor.FromFloat32(p.Shape(), data[1:])
	copyG := tensor.FromFloat32(g.Shape(), data[:n])
	step := func(p, g *tensor.Tensor) {
		o := NewCautiousAdamW([]*tensor.Tensor{p}, .01)
		if err := o.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
	}
	step(p, g)
	step(ref, copyG)
	for i, v := range p.Storage().F32() {
		if v != ref.Storage().F32()[i] {
			t.Fatalf("overlapping gradient changed weight %d", i)
		}
	}
}
