package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A strided parameter forces scalar updates. Check all three FP64
// moment streams even when narrowing hides a difference in the weight.
func TestAdEMAMixDenseState(t *testing.T) {
	types := []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64}
	for _, pd := range types {
		for _, gd := range types {
			for _, transpose := range []bool{false, true} {
				// Native FP32/64 pairs retain their original rounding path.
				if !transpose && pd == gd && !pd.IsFloat16() {
					continue
				}
				checkAdEMAMixState(t, pd, gd, transpose)
			}
		}
	}
}

func checkAdEMAMixState(t *testing.T, pd, gd tensor.Dtype, transpose bool) {
	rows, cols := 19, 1031
	if pd == tensor.BF16 && gd == tensor.F16 {
		rows = 257
	}
	view := func(dt tensor.Dtype) *tensor.Tensor {
		x, err := tensor.New(dt, tensor.Shape{cols, rows}).Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	raw := tensor.New(pd, tensor.Shape{rows + 2, cols})
	raw.SetF64(7, 0, 0)
	raw.SetF64(-9, rows+1, 0)
	p, err := raw.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	ref := view(pd)
	g := tensor.New(gd, p.Shape())
	if transpose {
		g = view(gd)
	}
	for i := range p.Numel() {
		x := math.Sin(float64(i) * .07)
		p.SetF64(x, i/cols, i%cols)
		ref.SetF64(x, i/cols, i%cols)
	}
	opt := func(x *tensor.Tensor) *AdEMAMix {
		return NewAdEMAMix([]*tensor.Tensor{x}, .003, WithAdEMAMixBetas(.87, .96, .997), WithAdEMAMixAlpha(4.2), WithAdEMAMixWeightDecay(.03))
	}
	fast, slow := opt(p), opt(ref)
	for step := range 5 {
		for i := range p.Numel() {
			g.SetF64(math.Cos(float64(i)*.37+float64(step))/7, i/cols, i%cols)
		}
		for _, o := range []*AdEMAMix{fast, slow} {
			if err := o.Step(func(*tensor.Tensor) *tensor.Tensor {
				if step == 2 {
					return nil
				}
				return g
			}); err != nil {
				t.Fatal(err)
			}
		}
		for i := range p.Numel() {
			r, c := i/cols, i%cols
			for j, pair := range [4][2]float64{{fast.m1[0][i], slow.m1[0][i]}, {fast.m2[0][i], slow.m2[0][i]}, {fast.v[0][i], slow.v[0][i]}, {p.AtF64(r, c), ref.AtF64(r, c)}} {
				if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
					t.Fatalf("%v/%v transpose=%t step %d index %d field %d got %x want %x", pd, gd, transpose, step, i, j, pair[0], pair[1])
				}
			}
		}
	}
	if raw.AtF64(0, 0) != 7 || raw.AtF64(rows+1, 0) != -9 {
		t.Fatal("overwrote padding")
	}
}
