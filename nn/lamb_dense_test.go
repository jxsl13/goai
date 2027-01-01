package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestLAMBMixedTrust(t *testing.T) {
	for _, tc := range []struct {
		p, g       tensor.Dtype
		rows, cols int
		transposed bool
	}{
		{tensor.F16, tensor.BF16, 7, 1031, false},
		{tensor.BF16, tensor.F16, 513, 517, false},
		{tensor.F32, tensor.BF16, 513, 517, true},
		{tensor.F32, tensor.F32, 513, 517, true},
		{tensor.F64, tensor.F16, 7, 2051, true},
		{tensor.F16, tensor.F64, 5, 2051, false},
		{tensor.F64, tensor.F32, 513, 517, false},
	} {
		t.Run(fmt.Sprintf("%v-%v-%d", tc.p, tc.g, tc.rows), func(t *testing.T) {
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
			ref := transposed(tc.p)
			g := tensor.New(tc.g, p.Shape())
			if tc.transposed {
				g = transposed(tc.g)
			}
			build := func(x *tensor.Tensor) *LAMB {
				return NewLAMB([]*tensor.Tensor{x}, .019, WithLAMBBetas(.83, .97), WithLAMBWeightDecay(.031))
			}
			fast, slow := build(p), build(ref)
			for step := range 5 {
				for i := range tc.rows {
					for j := range tc.cols {
						val := float64((i*tc.cols+j+step)%239-119) / 1024
						if step == 0 {
							val = 0
						}
						g.SetF64(val, i, j)
					}
				}
				// A transposed parameter forces the scalar path. Start with
				// zero norms, then exercise the unit trust fallback at zero weight.
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				if err := fast.Step(grad); err != nil {
					t.Fatal(err)
				}
				if err := slow.Step(grad); err != nil {
					t.Fatal(err)
				}
				for k := range fast.m[0] {
					row, col := k/tc.cols, k%tc.cols
					for _, pair := range [][2]float64{
						{fast.m[0][k], slow.m[0][k]},
						{fast.v[0][k], slow.v[0][k]},
						{fast.uScr[k], slow.uScr[k]},
						{p.AtF64(row, col), ref.AtF64(row, col)},
					} {
						if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
							t.Fatalf("step %d index %d got %g want %g", step, k, pair[0], pair[1])
						}
					}
				}
			}
			if raw.AtF64(0, 0) != 17 || raw.AtF64(tc.rows+1, 0) != -9 {
				t.Fatal("overwrote padding")
			}
		})
	}
}

func TestLAMBTrustReductions(t *testing.T) {
	// Cross both the parallel threshold and a tile boundary.
	const n = 1<<18 + 37
	p := tensor.New(tensor.F32, tensor.Shape{n})
	g := tensor.New(tensor.BF16, p.Shape())
	weights := p.Storage().F32()
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i) * .07))
		g.SetF64(math.Cos(float64(i)*.03), i)
	}
	l := NewLAMB([]*tensor.Tensor{p}, .01, WithLAMBWeightDecay(.03))
	u := make([]float64, n)
	wn, un := lambMixed[float32](l, p, g, l.m[0], l.v[0], u, 10, 1000)
	var wantW, wantU float64
	for i, val := range weights {
		wantW += float64(val) * float64(val)
		wantU += u[i] * u[i]
	}
	if wn != wantW || un != wantU {
		t.Fatalf("mixed norms %g,%g want %g,%g", wn, un, wantW, wantU)
	}
	grad := g.Cast(tensor.F32).Storage().F32()
	wn, un = lambDense(l, weights, grad, l.m[0], l.v[0], u, 10, 1000)
	wantW, wantU = parSumSqF32(weights, 0), parSumSqF64(u, 0)
	if wn != wantW || un != wantU {
		t.Fatalf("dense norms %g,%g want %g,%g", wn, un, wantW, wantU)
	}
}
