package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestMuonMixedViews(t *testing.T) {
	for _, tc := range []struct {
		p, g       tensor.Dtype
		rows, cols int
	}{
		{tensor.F16, tensor.BF16, 9, 1031},
		{tensor.BF16, tensor.F16, 1031, 9},
		{tensor.F32, tensor.F64, 31, 67},
		{tensor.F64, tensor.F32, 67, 31},
		{tensor.F32, tensor.BF16, 128, 160},
	} {
		shape := tensor.Shape{tc.rows, tc.cols}
		raw := tensor.New(tc.p, tensor.Shape{tc.rows + 2, tc.cols})
		raw.SetF64(7, 0, 0)
		raw.SetF64(-9, tc.rows+1, 0)
		p, err := raw.Slice(0, 1, tc.rows+1)
		if err != nil {
			t.Fatal(err)
		}
		g, err := tensor.New(tc.g, tensor.Shape{tc.cols, tc.rows}).Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		ref, grad := tensor.New(tc.p, shape), tensor.New(tc.g, shape)
		for i := range p.Numel() {
			r, c := i/tc.cols, i%tc.cols
			x := math.Sin(float64(i) * .07)
			p.SetF64(x, r, c)
			ref.SetF64(x, r, c)
		}
		newOpt := func(x *tensor.Tensor) *Muon { return NewMuon([]*tensor.Tensor{x}, .02, WithMuonWeightDecay(.01)) }
		fast, slow := newOpt(p), newOpt(ref)
		for step := range 3 {
			for i := range g.Numel() {
				r, c := i/tc.cols, i%tc.cols
				v := math.Cos(float64(i)*.37+float64(step)) / 7
				g.SetF64(v, r, c)
				grad.SetF64(v, r, c)
			}
			if err := fast.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
				t.Fatal(err)
			}
			if err := slow.Step(func(*tensor.Tensor) *tensor.Tensor { return grad }); err != nil {
				t.Fatal(err)
			}
			for i := range p.Numel() {
				r, c := i/tc.cols, i%tc.cols
				if math.Float64bits(fast.buf[0][i]) != math.Float64bits(slow.buf[0][i]) || math.Float64bits(p.AtF64(r, c)) != math.Float64bits(ref.AtF64(r, c)) {
					t.Fatalf("%v/%v %v step %d index %d momentum %x want %x parameter %x want %x", tc.p, tc.g, shape, step, i, fast.buf[0][i], slow.buf[0][i], p.AtF64(r, c), ref.AtF64(r, c))
				}
			}
		}
		if raw.AtF64(0, 0) != 7 || raw.AtF64(tc.rows+1, 0) != -9 {
			t.Fatal("overwrote padding")
		}
	}
}

func TestMuonWorkspaceStorage(t *testing.T) {
	for _, shape := range []tensor.Shape{{16, 4096}, {4096, 16}, {128, 128}} {
		mu := NewMuon([]*tensor.Tensor{tensor.New(tensor.F32, shape)}, .02)
		s := &mu.ns[0]
		if &mu.dir[0][0] != &s.bx.Storage().F64()[0] {
			t.Fatalf("%v direction has separate storage", shape)
		}
		if s.xt.Storage() != s.bx.Storage() && s.xt.Storage() != s.x.Storage() {
			t.Fatalf("%v transpose has separate storage", shape)
		}
		if s.a.Storage() == s.bm.Storage() || s.x.Storage() == s.bx.Storage() {
			t.Fatalf("%v simultaneous inputs and outputs overlap", shape)
		}
	}
}
