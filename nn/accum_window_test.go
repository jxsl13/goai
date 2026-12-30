package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestGradAccumHalfWords(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		// Cover every bit pattern, a nonzero offset and a scalar tail.
		const n = 1<<16 + 7
		p := tensor.New(dt, tensor.Shape{n})
		base := tensor.New(dt, tensor.Shape{n + 3})
		for i := range base.Storage().U16() {
			base.Storage().U16()[i] = uint16(i)
		}
		g, err := base.Slice(0, 3, n+3)
		if err != nil {
			t.Fatal(err)
		}
		a := NewGradAccumulator([]*tensor.Tensor{p})
		for round := range 2 {
			a.Add(func(*tensor.Tensor) *tensor.Tensor { return g })
			a.Add(func(*tensor.Tensor) *tensor.Tensor { return nil })
			a.Add(func(*tensor.Tensor) *tensor.Tensor { return g })
			got := a.GradFn()(p)
			want := tensor.New(dt, p.Shape())
			for i := range n {
				v := g.AtF64(i)
				sum := float64(0)
				sum += v
				sum += v
				if math.Float64bits(a.sums[p][i]) != math.Float64bits(sum) {
					t.Fatalf("%v round %d word %04x got sum %x want %x", dt, round, uint16(i+3), math.Float64bits(a.sums[p][i]), math.Float64bits(sum))
				}
				want.SetF64(sum*(1.0/3), i)
				if got.Storage().U16()[i] != want.Storage().U16()[i] {
					t.Fatalf("%v round %d word %04x got %x want %x", dt, round, uint16(i+3), got.Storage().U16()[i], want.Storage().U16()[i])
				}
			}
			a.Reset()
		}
	}
}

func TestGradAccumWindows(t *testing.T) {
	const rows, cols = 35, 129
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64, tensor.F16, tensor.BF16} {
		for _, layout := range []string{"offset", "transpose", "gapped"} {
			t.Run(fmt.Sprintf("%v/%s", dt, layout), func(t *testing.T) {
				ps := accumParams(dt, tensor.Shape{rows, cols}, 2)
				a := NewGradAccumulator(ps)
				if cap(a.sums[ps[1]]) != 0 {
					t.Fatal("allocated inactive sum")
				}
				var retained *tensor.Tensor
				var snapshot float64
				for window := range 3 {
					slow := NewGradAccumulator(ps)
					for step := range 5 {
						shape := tensor.Shape{rows + 1, cols}
						if layout == "transpose" {
							shape = tensor.Shape{cols, rows + 1}
						}
						if layout == "gapped" {
							shape = tensor.Shape{rows, cols + 1}
						}
						src := tensor.New(dt, shape)
						accumMutate(src, uint64(step+7*window+1))
						var err error
						if layout == "transpose" {
							src, err = src.Transpose(0, 1)
							if err != nil {
								t.Fatal(err)
							}
						}
						axis := 0
						if layout == "gapped" {
							axis = 1
						}
						g, err := src.Slice(axis, 1, src.Shape()[axis])
						if err != nil {
							t.Fatal(err)
						}
						fn := func(p *tensor.Tensor) *tensor.Tensor {
							if p == ps[window%2] && step != 0 && step != 3 {
								return g
							}
							return nil
						}
						a.Add(fn)
						slowGradAccumulatorAdd(slow, fn)
					}
					if a.Steps() != 5 {
						t.Fatal("wrong step count")
					}
					for _, p := range ps {
						got, want := a.GradFn()(p), slowGradFnClosure(slow)(p)
						for i := range p.Numel() {
							r, c := i/cols, i%cols
							if math.Float64bits(got.AtF64(r, c)) != math.Float64bits(want.AtF64(r, c)) {
								t.Fatalf("window %d index %d mean %g want %g", window, i, got.AtF64(r, c), want.AtF64(r, c))
							}
						}
					}
					if window == 0 {
						if cap(a.sums[ps[1]]) != 0 {
							t.Fatal("nil gradients allocated sum")
						}
						retained = a.GradFn()(ps[0])
						snapshot = retained.AtF64(1, 1)
					}
					a.Reset()
					if a.GradFn()(ps[0]) != nil || retained.AtF64(1, 1) != snapshot {
						t.Fatal("reset changed an earlier gradient or exposed stale data")
					}
				}
			})
		}
	}
}

func TestGradAccumMixedSGD(t *testing.T) {
	const n = 1<<19 + 37
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		p := tensor.New(tensor.F32, tensor.Shape{n})
		ps := []*tensor.Tensor{p}
		acc := NewGradAccumulator(ps)
		opt := NewSGD(ps, 1.0/256, 0)
		grad := tensor.New(dt, p.Shape())
		want := make([]float32, n)
		for window := range 2 {
			sums := make([]float64, n)
			for step := range 3 {
				for i := range n {
					grad.SetF64(math.Sin(float64(i*13+step+window)), i)
					sums[i] += grad.AtF64(i)
				}
				acc.Add(func(*tensor.Tensor) *tensor.Tensor { return grad })
			}
			if err := opt.Step(acc.GradFn()); err != nil {
				t.Fatal(err)
			}
			acc.Reset()
			for i, v := range sums {
				mean := float32(v * (1.0 / 3))
				want[i] = float32(float64(want[i]) - float64(mean)/256)
				if p.Storage().F32()[i] != want[i] {
					t.Fatalf("%v step %d at %d got %v want %v", dt, window, i, p.Storage().F32()[i], want[i])
				}
			}
		}
	}
}

func TestGradAccumResetStridedFallback(t *testing.T) {
	base := tensor.New(tensor.F32, tensor.Shape{4, 5, 6})
	accumMutate(base, 51)
	view, err := base.Transpose(0, 2)
	if err != nil {
		t.Fatal(err)
	}
	p := tensor.New(tensor.F32, view.Shape())
	a := NewGradAccumulator([]*tensor.Tensor{p})
	a.Add(func(*tensor.Tensor) *tensor.Tensor { return tensor.Ones(tensor.F32, p.Shape()) })
	a.Reset()
	a.Add(func(*tensor.Tensor) *tensor.Tensor { return view })
	got := a.GradFn()(p)
	for i := range p.Numel() {
		idx := tensor.Unravel(i, p.Shape())
		if got.AtF64(idx...) != view.AtF64(idx...) {
			t.Fatalf("stale value at %v", idx)
		}
	}
}
