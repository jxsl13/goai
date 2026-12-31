package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkPreferenceLogProbs measures target log probabilities and the
// gradient of a weighted sum. The logits and upstream weights are fixed.
func BenchmarkPreferenceLogProbs(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	benchPreferenceLogProbs(b, cpu, 0)
}

func BenchmarkPaddedPreference(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	benchPreferenceLogProbs(b, cpu, 64)
}

func BenchmarkMaskedPreference(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	benchTokenScores(b, cpu, 0, true)
}

func tokenFixture(b *testing.B, seq, vocab, padding int, masked bool) (*tensor.Tensor, []int, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor) {
	buf := tensor.New(tensor.F32, tensor.Shape{seq, vocab + padding})
	x, err := buf.Slice(1, 0, vocab)
	if err != nil {
		b.Fatal(err)
	}
	for i := range x.Numel() {
		buf.Storage().F32()[i+i/vocab*padding] = float32((i*131+7)%1000) / 500
	}
	targets := make([]int, seq)
	cot := tensor.New(tensor.F32, tensor.Shape{seq})
	for i := range targets {
		targets[i] = i * 977 % vocab
		cot.Storage().F32()[i] = float32(i%17-8) / 16
	}
	old := tensor.Full(tensor.F32, tensor.Shape{seq}, -10)
	ref := tensor.Full(tensor.F32, tensor.Shape{seq}, -10.25)
	if masked {
		for i, id := range targets {
			buf.Storage().F32()[i*(vocab+padding)+(id+1)%2] = float32(math.Inf(-1))
		}
	}
	return x, targets, cot, old, ref
}

func benchPreferenceLogProbs(b *testing.B, cpu backend.Backend, padding int) {
	benchTokenScores(b, cpu, padding, false)
}
func benchTokenScores(b *testing.B, cpu backend.Backend, padding int, masked bool) {
	for _, shape := range []tensor.Shape{{32, 4096}, {128, 32000}, {64, 128256}} {
		seq, vocab := shape[0], shape[1]
		x, targets, cot, old, ref := tokenFixture(b, seq, vocab, padding, masked)
		ctx := backend.NewContext().WithBackend(cpu)
		for _, mode := range []string{"forward", "training", "grpo"} {
			b.Run(fmt.Sprintf("%dx%d/%s", seq, vocab, mode), func(b *testing.B) {
				run := func() {
					if mode == "forward" {
						if _, err := nn.TokenLogProbs(ctx, x, targets); err != nil {
							b.Fatal(err)
						}
						return
					}
					tape := autograd.NewTapeOn(cpu)
					lp, err := nn.TokenLogProbs(tape.Context(), x, targets)
					if err != nil {
						b.Fatal(err)
					}
					if mode == "grpo" {
						loss, err := nn.GRPOLoss(tape.Context(), lp, old, ref, cot)
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnce(loss, []*tensor.Tensor{x}); err != nil {
							b.Fatal(err)
						}
					} else if err = tape.BackwardOnceGrad(lp, cot, []*tensor.Tensor{x}); err != nil {
						b.Fatal(err)
					}
					if tape.Grad(x) == nil {
						b.Fatal("missing logit gradient")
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
}
