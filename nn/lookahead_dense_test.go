package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A transposed reference uses the original scalar capture and sync.
// Compare the unrounded slow state as well as visible parameter values.
func TestLookaheadDenseState(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, rows := range []int{3, 257} {
			const cols = 1031
			raw := tensor.New(dt, tensor.Shape{rows + 2, cols})
			raw.SetF64(7, 0, 0)
			raw.SetF64(-9, rows+1, 0)
			p, err := raw.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := tensor.New(dt, tensor.Shape{cols, rows}).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			fill := func(step int) {
				for i := range p.Numel() {
					x := math.Sin(float64(i)*.07 + float64(step))
					p.SetF64(x, i/cols, i%cols)
					ref.SetF64(x, i/cols, i%cols)
				}
			}
			fill(0)
			wrap := func(x *tensor.Tensor) *Lookahead {
				return NewLookahead(NewSGD(nil, 0, 0), []*tensor.Tensor{x}, WithLookaheadK(2), WithLookaheadAlpha(.37))
			}
			fast, slow := wrap(p), wrap(ref)
			for step := range 7 {
				if step > 0 {
					fill(step)
					for _, o := range []*Lookahead{fast, slow} {
						if err := o.Step(nil); err != nil {
							t.Fatal(err)
						}
					}
				}
				for i := range p.Numel() {
					r, c := i/cols, i%cols
					if math.Float64bits(fast.slow[0][i]) != math.Float64bits(slow.slow[0][i]) || math.Float64bits(p.AtF64(r, c)) != math.Float64bits(ref.AtF64(r, c)) {
						t.Fatalf("%v rows=%d step=%d index=%d slow %x want %x fast %x want %x", dt, rows, step, i, fast.slow[0][i], slow.slow[0][i], p.AtF64(r, c), ref.AtF64(r, c))
					}
				}
			}
			if raw.AtF64(0, 0) != 7 || raw.AtF64(rows+1, 0) != -9 {
				t.Fatal("overwrote padding")
			}
		}
	}
}

// A NaN in the middle of a group must not cause earlier coordinates
// to be interpolated twice when scalar execution resumes.
func TestLookaheadNaNReplay(t *testing.T) {
	checkLookaheadNaN[float32](t)
	checkLookaheadNaN[float64](t)
}

func checkLookaheadNaN[T float32 | float64](t *testing.T) {
	fast := make([]T, 83)
	slow := make([]float64, len(fast))
	for i := range fast {
		fast[i] = T(i)
		slow[i] = -.25
	}
	fast[37] = T(math.NaN())
	lookaheadSync(fast, slow, .5, true)
	for i, x := range fast {
		if i == 37 {
			if !math.IsNaN(float64(x)) || !math.IsNaN(slow[i]) {
				t.Fatal("lost NaN")
			}
			continue
		}
		want := (float64(i) - .25) * .5
		if float64(x) != want || slow[i] != want {
			t.Fatalf("index %d got %v, %v want %v", i, x, slow[i], want)
		}
	}
}
