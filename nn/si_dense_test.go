package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSIMixedTrajectory(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(dt.String(), func(t *testing.T) {
			const rows, cols = 79, 17
			raw := tensor.Randn(dt, 71, tensor.Shape{rows + 2, cols})
			p, err := raw.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			s := NewSI([]*tensor.Tensor{p})
			ref := make([]float64, p.Numel())
			for i := range ref {
				ref[i] = p.AtF64(i/cols, i%cols)
			}
			prev := append([]float64(nil), ref...)
			om, bo := make([]float64, len(ref)), make([]float64, len(ref))
			for task := range 2 {
				for i, gd := range []tensor.Dtype{tensor.F32, tensor.BF16, tensor.F16, tensor.F64, dt} {
					g := tensor.Randn(gd, 73, tensor.Shape{rows, cols})
					if i%2 == task {
						x := tensor.Randn(gd, 74, tensor.Shape{cols + 1, rows})
						x, err = x.Slice(0, 1, cols+1)
						if err != nil {
							t.Fatal(err)
						}
						g, err = x.Transpose(0, 1)
						if err != nil {
							t.Fatal(err)
						}
					}
					for j := range ref {
						p.SetF64(float64((j+task+i)%31-15)/37, j/cols, j%cols)
					}
					p.SetF64(math.Copysign(0, -1), 0, 1)
					slowSIAccumulate(p, g, om, prev)
					if err := s.Accumulate([]*tensor.Tensor{g}); err != nil {
						t.Fatal(err)
					}
					slicesBitEqual(t, s.prev[0], prev, "previous")
					slicesBitEqual(t, s.omega[0], om, "path integral")
					slicesBitEqual(t, s.ref[0], ref, "fixed anchor")
				}
				// A final weight change after the last step must still advance both snapshots.
				p.SetF64(1.25, 0, 0)
				for i := range ref {
					cur := p.AtF64(i/cols, i%cols)
					d := cur - ref[i]
					bo[i] += om[i] / (d*d + SIDefaultDamping)
					om[i], prev[i], ref[i] = 0, cur, cur
				}
				s.Consolidate(0)
				slicesBitEqual(t, s.prev[0], prev, "next step")
				slicesBitEqual(t, s.ref[0], ref, "new anchor")
				slicesBitEqual(t, s.bigOmega[0], bo, "importance")
				slicesBitEqual(t, s.omega[0], om, "reset")
			}
		})
	}
}

func TestSIParallelMixed(t *testing.T) {
	const rows, cols = 513, 517
	p := tensor.Randn(tensor.BF16, 81, tensor.Shape{rows, cols})
	g, err := tensor.Randn(tensor.F32, 82, tensor.Shape{cols, rows}).Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	s := NewSI([]*tensor.Tensor{p})
	prev := append([]float64(nil), s.prev[0]...)
	om := make([]float64, p.Numel())
	s.Params[0] = tensor.Randn(tensor.BF16, 83, p.Shape())
	slowSIAccumulate(s.Params[0], g, om, prev)
	if err := s.Accumulate([]*tensor.Tensor{g}); err != nil {
		t.Fatal(err)
	}
	slicesBitEqual(t, s.prev[0], prev, "parallel snapshot")
	slicesBitEqual(t, s.omega[0], om, "parallel contribution")
	s.Consolidate(0.1)
	slicesBitEqual(t, s.ref[0], prev, "parallel consolidation")
}

func TestSISpecialValues(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		const n = 39
		p, g := tensor.Ones(dt, tensor.Shape{n}), tensor.Ones(dt, tensor.Shape{n})
		for i := range n {
			switch i % 6 {
			case 0:
				p.SetF64(math.Inf(1), i)
			case 1:
				g.SetF64(math.Inf(-1), i)
			case 2:
				p.SetF64(math.Float64frombits(0x7ff8123456789abc), i)
			case 3:
				g.SetF64(math.Float64frombits(0x7ff8abcde1234567), i)
			case 4:
				p.SetF64(math.Copysign(0, -1), i)
			case 5:
				g.SetF64(math.SmallestNonzeroFloat32, i)
			}
		}
		prev, omega := make([]float64, n), make([]float64, n)
		wantPrev, wantOmega := make([]float64, n), make([]float64, n)
		for range 2 {
			siAccumulate(p, g, omega, prev)
			slowSIAccumulate(p, g, wantOmega, wantPrev)
			slicesBitEqual(t, omega, wantOmega, dt.String()+" special omega")
			slicesBitEqual(t, prev, wantPrev, dt.String()+" special prev")
		}
	}
}
