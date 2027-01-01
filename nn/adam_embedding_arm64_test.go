package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestAdamEmbeddingTrajectory(t *testing.T) {
	for _, pd := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(pd.String(), func(t *testing.T) {
			const rows, cols = 1025, 257
			raw := tensor.New(pd, tensor.Shape{rows + 2, cols})
			p, err := raw.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			q := tensor.New(pd, p.Shape())
			for i := range p.Numel() {
				x := float64(i%251-125) / 257
				if i == 0 {
					x = math.Copysign(0, -1)
				}
				if i == 12 {
					x = math.Float64frombits(0x7ff8123456789abc)
				}
				p.SetF64(x, i/cols, i%cols)
				q.SetF64(x, i/cols, i%cols)
			}
			opt := NewAdamW([]*tensor.Tensor{p}, .001, .1)
			dense := NewAdamW([]*tensor.Tensor{q}, .001, .1)
			dense.active = nil
			for step, gd := range []tensor.Dtype{pd, tensor.F64, tensor.F32, tensor.BF16, tensor.F16, pd, pd} {
				g, err := tensor.New(gd, tensor.Shape{rows + 2, cols}).Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				if step != 5 {
					for _, i := range []int{adamBlock * (1 + step), adamBlock*(3+step) - 1, p.Numel() - 1} {
						g.SetF64(float64(i%73+1)/79, i/cols, i%cols)
					}
				}
				if step == 2 {
					g.SetF64(math.Copysign(0, -1), 13, 9)
				}
				if step == 3 {
					g.SetF64(math.NaN(), 111, 73)
				}
				if step == 4 {
					opt.WeightDecay, dense.WeightDecay = 0, 0
				}
				if step == 6 {
					g = tensor.Ones(gd, g.Shape())
				}
				for _, a := range []*Adam{opt, dense} {
					if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
						t.Fatal(err)
					}
				}
				if step == 0 && (opt.active[0] == nil || opt.active[0][0] || !opt.active[0][1]) {
					t.Fatal("inactive block classification changed")
				}
				if step == 6 && opt.active[0] != nil {
					t.Fatal("dense update retained tracking")
				}
				for i := range p.Numel() {
					r, c := i/cols, i%cols
					for j, pair := range [3][2]float64{{p.AtF64(r, c), q.AtF64(r, c)}, {opt.m[0][i], dense.m[0][i]}, {opt.v[0][i], dense.v[0][i]}} {
						if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
							t.Fatalf("step %d index %d field %d got %x want %x", step, i, j, pair[0], pair[1])
						}
					}
				}
			}
			if raw.AtF64(0, cols-1) != 0 || raw.AtF64(rows+1, 0) != 0 {
				t.Fatal("overwrote padding")
			}
		})
	}
}

func TestAdamEmbeddingCheckpoint(t *testing.T) {
	p := tensor.New(tensor.F32, tensor.Shape{1024, 256})
	a := NewAdamW([]*tensor.Tensor{p}, .01, .1)
	st := a.State()
	st["m/0"].SetF64(.1, 127, 23)
	st["v/0"].SetF64(.01, 127, 23)
	st["extra"] = st["t"]
	if err := a.LoadState(st); err == nil {
		t.Fatal("accepted invalid checkpoint")
	}
	if a.active[0] == nil || a.m[0][127*256+23] != 0 {
		t.Fatal("failed restore mutated tracking or state")
	}
	delete(st, "extra")
	if err := a.LoadState(st); err != nil {
		t.Fatal(err)
	}
	if a.active[0] != nil {
		t.Fatal("restored moments cannot be assumed zero")
	}
	g := tensor.ZerosLike(p)
	if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
		t.Fatal(err)
	}
	if p.AtF64(127, 23) >= 0 {
		t.Fatal("lost restored momentum on zero input")
	}
}
