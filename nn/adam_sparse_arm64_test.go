package nn

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestAdamF32SparseTrajectory(t *testing.T) {
	const rows, cols = 1025, 257
	raw := tensor.New(tensor.F32, tensor.Shape{rows + 2, cols})
	p, err := raw.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	g := tensor.New(tensor.F32, p.Shape())
	weights, grad := flatF32(p), flatF32(g)
	for i := range weights {
		weights[i] = float32(i%503-251) / 512
	}
	weights[11] = math.Float32frombits(0x80000000)
	weights[12] = math.Float32frombits(0x7f800123)
	weights[13] = math.SmallestNonzeroFloat32
	a := NewAdamWF32([]*tensor.Tensor{p}, .001, .1)
	want := slices.Clone(weights)
	m, v := make([]float32, len(want)), make([]float32, len(want))
	for step := 1; step <= 8; step++ {
		clear(grad)
		switch step {
		case 1:
			// Only the last lane of a block is nonzero.
			grad[2*adamBlock-1] = .9
			grad[len(grad)-1] = -.2
		case 2:
			grad[7*adamBlock+3] = .03
		case 3:
			grad[adamBlock*11+23] = math.Float32frombits(0x80000000)
		case 4:
			a.WeightDecay = 0
		case 5:
			grad[adamBlock*17+2] = math.Float32frombits(0x7fc00123)
		case 6:
			a.WeightDecay = .2
			for i := range grad {
				grad[i] = .01
			}
		case 8:
			grad[99] = -.9
		}
		referenceAdamF32(want, grad, m, v, a, step)
		if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
		if step == 1 && (a.active[0] == nil || a.active[0][0] || !a.active[0][1]) {
			t.Fatal("incorrect initial block tracking")
		}
		if step == 6 && a.active[0] != nil {
			t.Fatal("dense update should retire block tracking")
		}
		matchAdamF32Bits(t, "parameter", weights, want)
		matchAdamF32Bits(t, "first moment", a.m[0], m)
		matchAdamF32Bits(t, "second moment", a.v[0], v)
	}
	if raw.AtF64(0, cols-1) != 0 || raw.AtF64(rows+1, 0) != 0 {
		t.Fatal("wrote outside parameter")
	}
}

func TestAdamF32ColdBlockEveryLane(t *testing.T) {
	var p, g [adamBlock]float32
	for i := range p {
		p[i] = 1
	}
	for i := range g {
		g[i] = math.Float32frombits(1 << uint(i%32))
		if adamColdBlock(&p[0], &g[0], .5) {
			t.Fatalf("missed nonzero bits at %d", i)
		}
		g[i] = 0
	}
	for i, x := range p {
		if x != 1 {
			t.Fatalf("changed weight %d before replay", i)
		}
	}
	if !adamColdBlock(&p[0], &g[0], .5) {
		t.Fatal("zero block declined")
	}
	for i, x := range p {
		if x != .5 {
			t.Fatalf("missed decay at %d", i)
		}
	}
}

func TestAdamF32SparseFallback(t *testing.T) {
	const rows, cols = 1024, 256
	for _, overlap := range []bool{false, true} {
		raw := tensor.New(tensor.F32, tensor.Shape{rows + 1, cols})
		p, err := raw.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		g := tensor.New(tensor.F32, p.Shape())
		a := NewAdamF32([]*tensor.Tensor{p}, .001)
		if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return nil }); err != nil {
			t.Fatal(err)
		}
		if a.active[0] == nil {
			t.Fatal("missing gradient retired tracking")
		}
		if overlap {
			g, err = raw.Slice(0, 0, rows)
			if err != nil {
				t.Fatal(err)
			}
			g.SetF64(1, 0, 0)
		} else {
			// Zero divided by zero makes this an invalid decay-only step.
			a.Eps = 0
		}
		if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
			t.Fatal(err)
		}
		if a.active[0] != nil {
			t.Fatal("unsafe update retained block tracking")
		}
		if overlap {
			if p.AtF64(rows-1, 0) == 0 {
				t.Fatal("overlap lost sequential dependency")
			}
		} else if !math.IsNaN(p.AtF64(0, 0)) {
			t.Fatal("zero epsilon did not propagate NaN")
		}
	}
}
