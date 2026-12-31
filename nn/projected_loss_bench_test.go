package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkProjectedLoss(b *testing.B) { benchProjectedLoss(b, backend.Default()) }

func benchProjectedLoss(b *testing.B, be backend.Backend) {
	const width, vocab = 128, 8192
	for _, tc := range []struct {
		rows, active int
		tied, frozen bool
	}{
		{2048, 1, false, true},
		{2048, 8, false, false},
		{512, 16, false, false},
		{512, 256, false, false},
		{512, 512, false, false},
		{512, 16, true, false},
		{512, 16, true, true},
		{512, 0, true, false},
	} {
		name := fmt.Sprintf("n%d-k%d-tied%t-frozen%t", tc.rows, tc.active, tc.tied, tc.frozen)
		b.Run(name, func(b *testing.B) {
			matrix := func(r, c, k int) *tensor.Tensor {
				t := tensor.New(tensor.F32, tensor.Shape{r, c})
				for i := range t.Storage().F32() {
					t.Storage().F32()[i] = float32(i%k-k/2) / 1024
				}
				return t
			}
			x := matrix(tc.rows, width, 251)
			r, c := width, vocab
			if tc.tied {
				r, c = c, r
			}
			w := matrix(r, c, 239)
			targets := tensor.Full(tensor.F32, tensor.Shape{tc.rows}, -100)
			for i := tc.rows - tc.active; i < tc.rows; i++ {
				targets.SetF64(float64((i*71+3)%vocab), i)
			}
			inputs := []*tensor.Tensor{x, w}
			if tc.frozen {
				inputs = inputs[:1]
			}
			for _, path := range []string{"dense", "select"} {
				b.Run(path, func(b *testing.B) {
					run := func() {
						tape := autograd.NewTapeOn(be)
						ctx := tape.Context()
						mask := nn.WithIgnoreIndex(-100)
						var loss *tensor.Tensor
						var err error
						if path == "dense" {
							var logits *tensor.Tensor
							if tc.tied {
								logits, err = nn.TiedProjection(ctx, x, w)
							} else {
								var out []*tensor.Tensor
								out, err = backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x, w}, nil)
								if err == nil {
									logits = out[0]
								}
							}
							if err == nil {
								loss, err = nn.CrossEntropy(ctx, logits, targets, mask)
							}
						} else if tc.tied {
							loss, err = nn.TiedCrossEntropy(ctx, x, w, targets, mask)
						} else {
							loss, err = nn.LinearCrossEntropy(ctx, x, w, targets, mask)
						}
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnce(loss, inputs); err != nil {
							b.Fatal(err)
						}
						for _, p := range inputs {
							if tape.Grad(p) == nil {
								b.Fatal("missing gradient")
							}
						}
					}
					run()
					b.ReportAllocs()
					for b.Loop() {
						run()
					}
				})
			}
		})
	}
}
