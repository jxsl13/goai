//go:build darwin && cgo

package gpu

import (
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestSingleMetalEagerPromptContinuation(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	dec, err := NewSingleMetalBatchDecoder(metalLiquidFixture(t, "lfm3"), 64)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	run := singlePromptProbe(t, s)
	// Cross the fixture's nine-token local attention window and retain
	// a generated token as part of the consumed convolution history.
	initial := []int{8, 30, 11, 37, 21, 22, 38, 17, 25, 30, 31, 10}
	generated, _ := run(initial, 2, 0, true)
	extended := slices.Concat(initial, generated, []int{13})
	warm, a := run(extended, 1, len(initial)+1, true)
	// A repeated prompt can sample the live final logits with the new sampler.
	repeated, replay := run(extended, 1, len(extended), true)
	if !slices.Equal(warm, repeated) || !slices.Equal(a, replay) {
		t.Fatal("sampling the resident row changed its logits or token")
	}
	continued, _ := run(extended, 4, len(extended), true)
	recomputed, _ := run(extended, 4, 0, false)
	if !slices.Equal(continued, recomputed) {
		t.Fatalf("continuation from the resident row = %v; cold continuation = %v", continued, recomputed)
	}
	cold, b := run(extended, 1, 0, false)
	if !slices.Equal(warm, cold) || len(a) != 64 || len(b) != len(a) {
		t.Fatalf("warm and cold outputs differ: %v vs %v, %d vs %d logits", warm, cold, len(a), len(b))
	}
	for i := range a {
		if !(math.Abs(a[i]-b[i]) <= 0.008*max(1, math.Abs(b[i]))) {
			t.Fatalf("logit %d: warm %g, cold %g", i, a[i], b[i])
		}
	}
	branch := slices.Concat(initial, []int{61, 43})
	run(branch, 1, 0, true)
	// A decoder failure after a hit must discard that live history.
	invalid := slices.Concat(branch, []int{64})
	failed, err := s.Submit(t.Context(), BatchRequest{Prompt: invalid, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := failed.Next(t.Context()); err == nil || err == io.EOF || failed.CachedPromptTokens() != len(branch) {
		t.Fatalf("invalid token after live prefix: cached %d, error %v", failed.CachedPromptTokens(), err)
	}
	retry := slices.Concat(branch, []int{12})
	run(retry, 1, 0, true)
	disabled := slices.Concat(retry, []int{18})
	run(disabled, 1, 0, false)
	run(slices.Concat(disabled, []int{11}), 1, 0, true)
}

func singlePromptProbe(t *testing.T, s *BatchScheduler) func([]int, int, int, bool) ([]int, []float64) {
	return func(prompt []int, count, reused int, cache bool) ([]int, []float64) {
		t.Helper()
		sampler := new(prefixProbeSampler)
		stream, err := s.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: count, Sampler: sampler, CachePrompt: &cache})
		if err != nil {
			t.Fatal(err)
		}
		var output []int
		for {
			token, err := stream.Next(t.Context())
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			output = append(output, token)
		}
		if len(output) != count || stream.CachedPromptTokens() != reused {
			t.Fatalf("generated %d tokens, reused %d; want %d and %d", len(output), stream.CachedPromptTokens(), count, reused)
		}
		return output, sampler.logits
	}
}

func TestSingleMetalNemotronPromptBranch(t *testing.T) {
	dec, err := NewSingleMetalBatchDecoder(mappedNemotronFixture(t), 32)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	run := singlePromptProbe(t, s)
	prompt := []int{3, 7, 1, 9, 4, 2, 8}
	generated, _ := run(prompt, 3, 0, true)
	// The final sample has not yet been consumed by the decoder.
	run(slices.Concat(prompt, generated, []int{5}), 1, len(prompt)+2, true)
	// Rewind across both generated and prompt tokens. Recompute the final
	// token on a repeat so the sampler never reads stale logits.
	branch := []int{3, 7, 1, 9, 5, 6}
	warm, a := run(branch, 1, 4, true)
	repeat, b := run(branch, 1, len(branch)-1, true)
	cold, c := run(branch, 1, 0, false)
	if !slices.Equal(warm, cold) || !slices.Equal(repeat, cold) || len(c) == 0 || len(a) != len(c) || len(b) != len(c) {
		t.Fatalf("branch %v, repeat %v, cold %v", warm, repeat, cold)
	}
	for i, v := range c {
		if !(math.Abs(a[i]-v) < 0.003 && math.Abs(b[i]-v) < 0.003) {
			t.Fatalf("logit %d: branch %g, repeat %g, cold %g", i, a[i], b[i], v)
		}
	}
	run(branch, 1, 0, true)
	run([]int{5, 6, 7}, 1, 0, true)
}
