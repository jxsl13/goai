package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

type grokfastObserve struct {
	p   *tensor.Tensor
	got *tensor.Tensor
}

func (b *grokfastObserve) Step(grad GradFn) error {
	b.got = grad(b.p)
	if b.got != grad(b.p) {
		panic("gradient lookup was not stable")
	}
	return nil
}

// Keep a separate FP64 window so a lossy slot conversion is exposed
// even when the current amplified output rounds to the same half value.
func TestGrokfastMixedHistory(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, warm := range []bool{false, true} {
			for _, sum := range []bool{false, true} {
				checkGrokfastHistory(t, dt, warm, sum)
			}
		}
	}
}

func checkGrokfastHistory(t *testing.T, dt tensor.Dtype, warm, sum bool) {
	const rows, cols = 5, 1031
	shape := tensor.Shape{rows, cols}
	p := tensor.New(dt, shape)
	ps := []*tensor.Tensor{p}
	mb, eb := &grokfastObserve{p: p}, &grokfastObserve{p: p}
	ma := NewGrokfastMA(mb, ps, WithGrokfastMAWindow(3), WithGrokfastMAWarmup(warm), WithGrokfastMASum(sum), WithGrokfastMALambda(.83))
	ema := NewGrokfast(eb, ps, WithGrokfastAlpha(.87), WithGrokfastLambda(.29))
	window := make([]float64, 3*p.Numel())
	total, mean := make([]float64, p.Numel()), make([]float64, p.Numel())
	wantM, wantE := tensor.New(dt, shape), tensor.New(dt, shape)
	count := 0
	for step, gd := range []tensor.Dtype{dt, dt, dt, tensor.BF16, tensor.Invalid, tensor.F16, tensor.F32, tensor.F64, tensor.F32, tensor.F64, dt, dt, dt} {
		var g *tensor.Tensor
		if gd != tensor.Invalid {
			var err error
			if step%2 == 1 {
				g, err = tensor.New(gd, tensor.Shape{cols, rows}).Transpose(0, 1)
			} else {
				g, err = tensor.New(gd, tensor.Shape{rows + 2, cols}).Slice(0, 1, rows+1)
			}
			if err != nil {
				t.Fatal(err)
			}
			for i := range p.Numel() {
				g.SetF64(math.Sin(float64(i)*.07+float64(step)), i/cols, i%cols)
			}
		}
		for _, opt := range []Optimizer{ma, ema} {
			calls := 0
			if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { calls++; return g }); err != nil {
				t.Fatal(err)
			}
			if calls != 1 {
				t.Fatalf("gradient queried %d times", calls)
			}
		}
		if g == nil {
			if mb.got != nil || eb.got != nil || ma.pos[0] != count%3 {
				t.Fatal("missing gradient advanced filter")
			}
			continue
		}
		slot := count % 3
		for i := range p.Numel() {
			r, c := i/cols, i%cols
			x := g.AtF64(r, c)
			k := slot*p.Numel() + i
			if count >= 3 {
				total[i] -= window[k]
			}
			window[k] = x
			total[i] += x
			y := x
			if !warm || count >= 2 {
				d := 1.0
				if !sum {
					d = float64(min(count+1, 3))
				}
				y += ma.Lambda * (total[i] / d)
			}
			if count == 0 {
				mean[i] = x
			}
			mean[i] = ema.Alpha*mean[i] + float64((1-ema.Alpha)*x)
			wantM.SetF64(y, r, c)
			wantE.SetF64(x+ema.Lambda*mean[i], r, c)
			for j, pair := range [][2]float64{{ma.sum[0][i], total[i]}, {ema.ema[0][i], mean[i]}, {mb.got.AtF64(r, c), wantM.AtF64(r, c)}, {eb.got.AtF64(r, c), wantE.AtF64(r, c)}, {ma.ring[0][slot].AtF64(r, c), x}} {
				if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
					t.Fatalf("%v/%v step %d index %d field %d got %x want %x", dt, gd, step, i, j, pair[0], pair[1])
				}
			}
		}
		count++
	}
}
