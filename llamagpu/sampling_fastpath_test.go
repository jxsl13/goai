package llamagpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestSampleTopKCandidatesIntoSortsPairsWithoutAllocating(t *testing.T) {
	indices := []int32{7, 2, 9, 1}
	values := []float32{0.25, 3, 1, 2}
	scratch := make([]float64, len(indices))
	sampler := nlp.NewSampler(1, nlp.WithTemperature(0), nlp.WithTopK(4))
	if got := sampleTopKCandidatesInto(sampler, indices, values, scratch); got != 2 {
		t.Fatalf("selected token = %d, want 2", got)
	}
	wantIndices := [...]int32{1, 2, 7, 9}
	wantValues := [...]float32{2, 3, 0.25, 1}
	for i := range indices {
		if indices[i] != wantIndices[i] || values[i] != wantValues[i] {
			t.Fatalf("pair[%d] = (%d,%v), want (%d,%v)", i, indices[i], values[i], wantIndices[i], wantValues[i])
		}
	}

	allocs := testing.AllocsPerRun(100, func() {
		copy(indices, []int32{7, 2, 9, 1})
		copy(values, []float32{0.25, 3, 1, 2})
		if got := sampleTopKCandidatesInto(sampler, indices, values, scratch); got != 2 {
			panic("candidate selection changed")
		}
	})
	if allocs != 0 {
		t.Fatalf("sampleTopKCandidatesInto allocations = %v, want 0", allocs)
	}
}

func TestDeviceTopKBoundary(t *testing.T) {
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	t.Setenv("GOAI_CUDA_TOPK_SAMPLE", "1")
	for _, tc := range []struct {
		name        string
		vocab, topK int
		temperature float64
		ranked      []float32
		want        bool
	}{
		{"distinct", 32, 2, 1, []float32{8, 4, 2}, true},
		{"tied cutoff", 32, 2, 1, []float32{8, 4, 4}, false},
		{"tied above cutoff", 32, 2, 1, []float32{4, 4, 2}, true},
		{"whole vocabulary", 3, 10, 1, []float32{4, 4, 4}, true},
		{"greedy cutoff tie", 32, 2, 0, []float32{8, 4, 4}, true},
		{"greedy tied maxima", 32, 2, 0, []float32{4, 4, 4}, false},
		{"infinite temperature", 32, 2, math.Inf(1), []float32{8, 4, 2}, false},
		{"scale overflow", 32, 2, math.SmallestNonzeroFloat64, []float32{8, 4, 2}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := nlp.NewSampler(19, nlp.WithTemperature(tc.temperature), nlp.WithTopK(tc.topK))
			fast, k := fastTopKSampler(s, tc.vocab)
			if fast != s || k != len(tc.ranked) {
				t.Fatalf("device sampler and candidate count = %p, %d", fast, k)
			}
			if got := completeTopK(s, tc.ranked, tc.vocab); got != tc.want {
				t.Fatalf("completeTopK = %v, want %v", got, tc.want)
			}
		})
	}
	for _, cfg := range []struct{ topK, vocab, width int }{{255, 512, 256}, {256, 512, 0}, {256, 256, 256}, {math.MaxInt, 200, 200}} {
		s := nlp.NewSampler(1, nlp.WithTopK(cfg.topK))
		if _, k := fastTopKSampler(s, cfg.vocab); k != cfg.width {
			t.Fatalf("top %d of %d requested %d candidates, want %d", cfg.topK, cfg.vocab, k, cfg.width)
		}
	}
	s := nlp.NewSampler(1, nlp.WithTopK(4), nlp.WithTopNSigma(1))
	if fast, _ := fastTopKSampler(s, 32); fast != nil {
		t.Fatal("top-n-sigma needs the full vocabulary before top-k")
	}
}
