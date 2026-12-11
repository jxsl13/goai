//go:build cgo && (arm64 || amd64) && (darwin || linux)

package goai_test

import (
	"slices"
	"testing"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

type quantGreedyTrace struct {
	sampler *nlp.Sampler
	logits  [][]float64
}

func (s *quantGreedyTrace) Sample(logits []float64) int {
	return s.SampleWithHistory(logits, nil)
}

func (s *quantGreedyTrace) SampleWithHistory(logits []float64, history []int) int {
	s.logits = append(s.logits, slices.Clone(logits))
	return s.sampler.SampleWithHistory(logits, history)
}

func TestQuantLlamaUsesRegisteredQ8KByDefault(t *testing.T) {
	q8k, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("native Q8_K unavailable on this processor")
	}
	previous := backend.Preference()
	t.Cleanup(func() { backend.SetPreference(previous...) })
	backend.SetPreference(backend.CPU)
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 7)
	if err != nil {
		t.Fatal(err)
	}
	quant, err := nlp.QuantizeLlama(model, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { quant.Close() })
	for _, prompt := range [][]int{{1}, {1, 21, 43}} {
		auto, explicit, scalar := &quantGreedyTrace{sampler: nlp.Greedy()}, &quantGreedyTrace{sampler: nlp.Greedy()}, &quantGreedyTrace{sampler: nlp.Greedy()}
		if _, err := quant.Generate(prompt, 3, auto); err != nil {
			t.Fatal(err)
		}
		if _, err := quant.Generate(prompt, 3, explicit, nlp.WithBackend(q8k)); err != nil {
			t.Fatal(err)
		}
		if _, err := quant.Generate(prompt, 3, scalar, nlp.WithBackend(backend.Default())); err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(auto.logits, explicit.logits, slices.Equal[[]float64]) {
			t.Fatalf("default generation did not use registered Q8_K for prompt %v", prompt)
		}
		if slices.EqualFunc(auto.logits, scalar.logits, slices.Equal[[]float64]) {
			t.Fatalf("explicit CPU override did not change the projection route for prompt %v", prompt)
		}
	}
}
