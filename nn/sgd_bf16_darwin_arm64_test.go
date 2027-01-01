package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// Test offset views with a partial vector, a full block boundary and
// uneven parallel worker ranges. A strided weight forces scalar updates.
func TestSGDBF16Trajectory(t *testing.T) {
	for _, gd := range []tensor.Dtype{tensor.BF16, tensor.F32} {
		for _, momentum := range []float64{0, .87} {
			for _, rows := range []int{1, 65, 4097} {
				const cols = 65
				raw := tensor.New(tensor.BF16, tensor.Shape{rows + 2, cols})
				p, err := raw.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				backing := tensor.New(tensor.BF16, tensor.Shape{rows, cols + 1})
				ref, err := backing.Slice(1, 1, cols+1)
				if err != nil {
					t.Fatal(err)
				}
				g, err := tensor.New(gd, tensor.Shape{rows + 2, cols}).Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range p.Numel() {
					x := math.Sin(float64(i) * .07)
					p.SetF64(x, i/cols, i%cols)
					ref.SetF64(x, i/cols, i%cols)
				}
				opt := NewSGD([]*tensor.Tensor{p}, .017, momentum)
				slow := NewSGD([]*tensor.Tensor{ref}, .017, momentum)
				for step := range 4 {
					for i := range g.Numel() {
						g.SetF64(math.Cos(float64(i)*.37+float64(step)), i/cols, i%cols)
					}
					g.SetF64(math.Copysign(0, -1), 0, 1)
					g.SetF64(0x1p-133, 0, 2)
					if step == 2 {
						g.SetF64(math.NaN(), rows-1, 31)
					}
					for _, s := range []*SGD{opt, slow} {
						if err := s.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
							t.Fatal(err)
						}
					}
					for i := range p.Numel() {
						r, c := i/cols, i%cols
						checkSGDBits(t, "weight", step, i, p.AtF64(r, c), ref.AtF64(r, c))
						if momentum != 0 {
							checkSGDBits(t, "velocity", step, i, opt.vel[0][i], slow.vel[0][i])
						}
					}
				}
				if raw.AtF64(0, cols-1) != 0 || raw.AtF64(rows+1, 0) != 0 {
					t.Fatal("overwrote padding")
				}
			}
		}
	}
}

func TestSGDBF16Replay(t *testing.T) {
	if !half.NativeBF16() {
		t.Skip("requires native BF16")
	}
	const n = 2*4096 + 17
	for _, dt := range []tensor.Dtype{tensor.BF16, tensor.F32} {
		p := tensor.Ones(tensor.BF16, tensor.Shape{n})
		g := tensor.Ones(dt, p.Shape())
		g.SetF64(math.NaN(), 4096+37)
		v := make([]float64, n)
		u := mixedUpdate{sgd: &SGD{LR: .125, Momentum: .9}, m: v}
		done := u.sgdBF16Prefix(p, g, 0, n)
		if done != 4096+32 {
			t.Fatalf("%v processed %d values", dt, done)
		}
		for i := range n {
			want, velocity := 1., 0.
			if i < done {
				want, velocity = .875, 1
			}
			if p.AtF64(i) != want || v[i] != velocity {
				t.Fatalf("%v index %d unexpected weight or velocity", dt, i)
			}
		}
	}
}
