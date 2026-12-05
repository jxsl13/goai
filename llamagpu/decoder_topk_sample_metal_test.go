//go:build darwin && cgo

package llamagpu_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/llamagpu"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// TestMetalDecoderTopKSampleMatchesFallback proves that Metal's resident TopKN path preserves the
// complete public Generate contract, including the sampler's RNG consumption and token sequence.
func TestMetalDecoderTopKSampleMatchesFallback(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 2048, Ctx: 96, Dim: 256, Heads: 8, KVHeads: 2, Layers: 4,
		Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}
	model, err := nlp.NewLlama(cfg, 5)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{1, 9, 42, 17}
	newSampler := func() nlp.TokenSampler {
		return nlp.NewSampler(1234,
			nlp.WithTemperature(0.8), nlp.WithTopK(40), nlp.WithTopP(0.92),
		)
	}
	const maxNew = 48

	fastDecoder, err := llamagpu.New(model)
	if err != nil {
		t.Fatal(err)
	}
	fast, err := fastDecoder.Generate(prompt, maxNew, newSampler())
	fastDecoder.Release()
	if err != nil {
		t.Fatal(err)
	}

	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "0")
	fallbackDecoder, err := llamagpu.New(model)
	if err != nil {
		t.Fatal(err)
	}
	fallback, err := fallbackDecoder.Generate(prompt, maxNew, newSampler())
	fallbackDecoder.Release()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fast, fallback) {
		for i := range min(len(fast), len(fallback)) {
			if fast[i] != fallback[i] {
				t.Fatalf("token %d: resident=%d fallback=%d", i, fast[i], fallback[i])
			}
		}
		t.Fatalf("generated lengths differ: resident=%d fallback=%d", len(fast), len(fallback))
	}
}

// An all-zero output projection ties every token, including those outside the
// device candidate buffer. Check the first prompt sample and later decode steps.
func TestMetalDecoderTopKWithTiedLogits(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	t.Setenv("GOAI_CUDA_TOPK_SAMPLE", "1")
	cfg := nlp.LlamaConfig{Vocab: 4096, Ctx: 16, Dim: 64, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 128, Eps: 1e-5, RopeBase: 10000}
	m, err := nlp.NewLlama(cfg, 5)
	if err != nil {
		t.Fatal(err)
	}
	m.Out = tensor.New(m.Out.Dtype(), m.Out.Shape())
	decoder, err := llamagpu.New(m)
	if err != nil {
		t.Fatal(err)
	}
	defer decoder.Release()
	newSampler := func() *nlp.Sampler { return nlp.NewSampler(19, nlp.WithTemperature(1), nlp.WithTopK(40)) }
	prompt := []int{1, 3}
	got, err := decoder.Generate(prompt, 8, newSampler())
	if err != nil {
		t.Fatal(err)
	}
	host := newSampler()
	logits := make([]float64, cfg.Vocab)
	for i, token := range got[len(prompt):] {
		if want := host.Sample(logits); token != want {
			t.Fatalf("step %d: device %d, full vocabulary %d", i, token, want)
		}
	}
	if len(got) != len(prompt)+8 {
		t.Fatalf("generated %d tokens, want 8", len(got)-len(prompt))
	}
}
