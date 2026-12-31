package nlp_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkSupervisedTraining includes the embedding, one complete
// transformer block, final norm, vocabulary projection and all gradients.
func BenchmarkSupervisedTraining(b *testing.B) {
	const length, width, vocab = 128, 64, 8192
	tokens := make([]int, length)
	for i := range tokens {
		tokens[i] = (i*37 + 3) % (vocab - 1)
	}
	bench := func(b *testing.B, ps []*tensor.Tensor, loss func(*backend.Context) (*tensor.Tensor, error)) {
		for j, p := range ps {
			for i := range p.Storage().F64() {
				v := float64((i*17+j*31)%251-125) / 2048
				if j == 2 || j == 8 || j == 14 {
					v++
				}
				p.Storage().F64()[i] = v
			}
		}
		run := func() {
			tape := autograd.NewTape()
			y, err := loss(tape.Context())
			if err != nil {
				b.Fatal(err)
			}
			if err = tape.BackwardOnce(y, ps); err != nil {
				b.Fatal(err)
			}
			for _, p := range ps {
				if tape.Grad(p) == nil {
					b.Fatal("missing parameter gradient")
				}
			}
		}
		run()
		b.ReportAllocs()
		for b.Loop() {
			run()
		}
	}
	for _, count := range []int{8, 64, 128} {
		b.Run(fmt.Sprintf("diffusion-%d", count), func(b *testing.B) {
			m, err := nlp.NewDiffusionLM(nlp.DiffusionLMConfig{Vocab: vocab - 1, Ctx: length, Dim: width, Layers: 1, Heads: 4}, 42)
			if err != nil {
				b.Fatal(err)
			}
			corrupted := append([]int(nil), tokens...)
			for i := range count {
				corrupted[i*length/count] = m.MaskID()
			}
			bench(b, m.Params(), func(ctx *backend.Context) (*tensor.Tensor, error) {
				return m.MaskedLoss(ctx, corrupted, tokens, float64(count)/length)
			})
		})
	}
	for _, stage := range []int{0, 1} {
		b.Run(fmt.Sprintf("coconut-%d", stage), func(b *testing.B) {
			m, err := nlp.NewCoconut(nlp.CoconutConfig{Vocab: vocab, Ctx: length, Dim: width, Layers: 1, Heads: 4}, 42)
			if err != nil {
				b.Fatal(err)
			}
			bench(b, m.Params(), func(ctx *backend.Context) (*tensor.Tensor, error) {
				return m.CurriculumLoss(ctx, tokens[:120], [][]int{{tokens[120]}}, tokens[121:], stage)
			})
		})
	}
}
