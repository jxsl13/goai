package nlp_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// A vocabulary row absent from the prompt can receive a gradient only
// through the output projection. Also check a repeated input row where
// the lookup and projection contributions must be added together.
func TestGemmaTiedHeadGradients(t *testing.T) {
	m1, m2 := gemmaHF(t), gemma2HF(t)
	for _, tc := range []struct {
		name    string
		table   *tensor.Tensor
		forward func(*backend.Context, []int) (*tensor.Tensor, error)
		refresh func()
	}{
		{"Gemma", m1.TokEmb, m1.Forward, m1.RefreshTiedHead},
		{"Gemma2", m2.TokEmb, m2.Forward, m2.RefreshTiedHead},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tokens := []int{3, 7, 3, 9}
			vocab := tc.table.Shape()[0]
			cpu, _ := backend.Get(backend.CPU)
			if cpu == nil {
				cpu = backend.Reference()
			}
			evaluate := func() float64 {
				tc.refresh()
				y, err := tc.forward(backend.NewContext().WithBackend(cpu), tokens)
				if err != nil {
					t.Fatal(err)
				}
				return y.AtF64(3, 0) + 0.25*y.AtF64(2, 3)
			}
			before := evaluate()
			// The inference cache is warm. A recording must still observe
			// changes to the embedding before the next cache refresh.
			origWeight := tc.table.AtF64(0, 0)
			tc.table.SetF64(origWeight+0.125, 0, 0)
			live, err := tc.forward(autograd.NewTapeOn(cpu).Context(), tokens)
			if err != nil {
				t.Fatal(err)
			}
			gotLive := live.AtF64(3, 0) + 0.25*live.AtF64(2, 3)
			if gotLive == before || math.Abs(gotLive-evaluate()) > 1e-9 {
				t.Fatal("recorded projection used stale weights")
			}
			tc.table.SetF64(origWeight, 0, 0)
			tc.refresh()
			for _, once := range []bool{false, true} {
				tape := autograd.NewTapeOn(cpu)
				y, err := tc.forward(tape.Context(), tokens)
				if err != nil {
					t.Fatal(err)
				}
				cot := tensor.New(y.Dtype(), tensor.Shape{len(tokens), vocab})
				cot.SetF64(1, 3, 0)
				cot.SetF64(0.25, 2, 3)
				if once {
					err = tape.BackwardOnceGrad(y, cot, []*tensor.Tensor{tc.table})
				} else {
					err = tape.BackwardGrad(y, cot)
				}
				if err != nil {
					t.Fatal(err)
				}
				grad := tape.Grad(tc.table)
				if grad == nil {
					t.Fatal("missing embedding gradient")
				}
				for _, row := range []int{0, 3} {
					const h = 1e-6
					orig := tc.table.AtF64(row, 0)
					tc.table.SetF64(orig+h, row, 0)
					plus := evaluate()
					tc.table.SetF64(orig-h, row, 0)
					minus := evaluate()
					tc.table.SetF64(orig, row, 0)
					tc.refresh()
					want := (plus - minus) / (2 * h)
					got := grad.AtF64(row, 0)
					if math.IsNaN(got) || math.Abs(want) < 1e-7 || math.Abs(got-want) > 1e-5*math.Max(1, math.Abs(want)) {
						t.Fatalf("once=%t row %d gradient %.12g, finite difference %.12g", once, row, got, want)
					}
				}
			}
		})
	}
}
