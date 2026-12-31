package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTokenDirect(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, layout := range []string{"pad0", "pad64", "masked"} {
		padding := 0
		if layout == "pad64" {
			padding = 64
		}
		b.Run(layout, func(b *testing.B) {
			for _, shape := range []tensor.Shape{{32, 4096}, {128, 32000}, {64, 128256}} {
				seq, vocab := shape[0], shape[1]
				x, targets, cot, old, ref := tokenFixture(b, seq, vocab, padding, layout == "masked")
				ctx := backend.NewContext().WithBackend(cpu)
				for _, mode := range []string{"training", "grpo"} {
					b.Run(fmt.Sprintf("%dx%d/%s", seq, vocab, mode), func(b *testing.B) {
						run := func() {
							if mode == "training" {
								if _, _, err := nn.TokenLogProbsAndGrad(ctx, x, targets, cot); err != nil {
									b.Fatal(err)
								}
							} else {
								if _, _, err := nn.TokenLossAndGrad(ctx, x, targets, func(c *backend.Context, lp *tensor.Tensor) (*tensor.Tensor, error) {
									return nn.GRPOLoss(c, lp, old, ref, cot)
								}); err != nil {
									b.Fatal(err)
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
			}
		})
	}
}
