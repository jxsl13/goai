package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestMARSMixedTrajectory(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(fmt.Sprint(dt), func(t *testing.T) {
			const rows, cols = 257, 1031
			transposed := func(d tensor.Dtype) *tensor.Tensor {
				x, err := tensor.New(d, tensor.Shape{cols, rows}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			raw := tensor.New(dt, tensor.Shape{rows + 2, cols})
			raw.SetF64(17, 0, 0)
			raw.SetF64(-9, rows+1, 0)
			p, err := raw.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			ref := transposed(dt)
			for i := range rows {
				for j := range cols {
					val := float64((i*cols+j)%251-125) / 256
					p.SetF64(val, i, j)
					ref.SetF64(val, i, j)
				}
			}
			build := func(x *tensor.Tensor) *MARS {
				return NewMARS([]*tensor.Tensor{x}, .003, WithMARSBetas(.83, .97), WithMARSWeightDecay(.07))
			}
			fast, slow := build(p), build(ref)
			for step, gd := range []tensor.Dtype{dt, tensor.BF16, tensor.F64, tensor.F32, tensor.F16, dt} {
				g := tensor.New(gd, p.Shape())
				if step == 1 || step == 4 {
					g = transposed(gd)
				}
				for k := range g.Numel() {
					g.SetF64(float64((k+step*13)%239-119)/1024, k/cols, k%cols)
				}
				for _, o := range []*MARS{fast, slow} {
					o.ClipRadius = []float64{1, 1, 0, 0, 1000, 1}[step]
					if step == 4 {
						o.Gamma = 0
					}
					if err := o.Step(func(*tensor.Tensor) *tensor.Tensor {
						if step == 3 {
							return nil
						}
						return g
					}); err != nil {
						t.Fatal(err)
					}
				}
				if fast.c != nil {
					t.Fatal("dense path allocated a full corrected gradient")
				}
				for k := range fast.m[0] {
					i, j := k/cols, k%cols
					if math.Float64bits(fast.m[0][k]) != math.Float64bits(slow.m[0][k]) || math.Float64bits(fast.v[0][k]) != math.Float64bits(slow.v[0][k]) ||
						math.Float64bits(fast.gPrev[0][k]) != math.Float64bits(slow.gPrev[0][k]) || math.Float64bits(p.AtF64(i, j)) != math.Float64bits(ref.AtF64(i, j)) {
						t.Fatalf("step %d index %d differs from scalar", step, k)
					}
				}
			}
			if raw.AtF64(0, 0) != 17 || raw.AtF64(rows+1, 0) != -9 {
				t.Fatal("overwrote padding")
			}
		})
	}
}

// A shared scratch buffer must be fully replaced between fallback
// parameters. An aliased gradient must be read before its weight changes.
func TestMARSSharedScratch(t *testing.T) {
	small := tensor.Ones(tensor.F32, tensor.Shape{17})
	large := tensor.Full(tensor.F32, tensor.Shape{4099}, -2)
	opt := NewMARS([]*tensor.Tensor{large, small}, .01, WithMARSClip(1))
	for range 3 {
		before := [][]float32{append([]float32(nil), large.Storage().F32()...), append([]float32(nil), small.Storage().F32()...)}
		if err := opt.Step(func(p *tensor.Tensor) *tensor.Tensor { return p }); err != nil {
			t.Fatal(err)
		}
		if cap(opt.c) != large.Numel() {
			t.Fatalf("scratch size %d", cap(opt.c))
		}
		for i, prev := range before {
			for j, v := range prev {
				if opt.gPrev[i][j] != float64(v) {
					t.Fatalf("parameter %d previous gradient %d changed", i, j)
				}
			}
		}
	}
}
