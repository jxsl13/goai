//go:build darwin && cgo

package gpu

import (
	"io"
	"math"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
)

// A tool call is followed by a prompt that leaves out the reasoning. What
// the scheduler evaluated of it while idle must give the same next token.
func TestMetalBackgroundPrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const capacity = 256
	known := make([]int, 150)
	for i := range known {
		known[i] = 4 + (i*7)%29
	}
	prior := append(known[:44:44], 40) // the known part forks before the last token
	next := append(known[:len(known):len(known)], 8, 9, 10)
	for _, family := range []string{"qwen35", "llama"} {
		raw := batchPrefixFixture(t, family, capacity)
		for _, slots := range []int{1, 2} {
			run := func(background bool) (int, []float64) {
				d, err := NewBatchedQuantMetalFromGGUF(raw, slots, capacity, WithMetalKVPoolTokens(slots*capacity))
				if err != nil {
					t.Fatal(err)
				}
				s, err := NewBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: true, CheckpointInterval: 32})
				if err != nil {
					d.Close()
					t.Fatal(err)
				}
				defer s.Close()
				ask := func(req BatchRequest) int {
					stream, err := s.Submit(t.Context(), req)
					if err != nil {
						t.Fatal(err)
					}
					for {
						if _, err := stream.Next(t.Context()); err == io.EOF {
							return stream.CachedPromptTokens()
						} else if err != nil {
							t.Fatal(err)
						}
					}
				}
				ask(BatchRequest{Prompt: prior, MaxNew: 5})
				if background {
					before := s.Metrics().PrefillTokens
					if err := s.Prefill(BatchRequest{Prompt: known}); err != nil {
						t.Fatal(err)
					}
					for start := time.Now(); s.Metrics().PrefillTokens < before+uint64(len(known)-len(prior)); time.Sleep(time.Millisecond) {
						if time.Since(start) > 10*time.Second {
							t.Fatalf("%s with %d slots: the prompt was not evaluated", family, slots)
						}
					}
				}
				var probe prefixProbeSampler
				return ask(BatchRequest{Prompt: next, MaxNew: 1, Sampler: &probe}), probe.logits
			}
			cold, want := run(false)
			warm, got := run(true)
			if cold >= len(prior) || warm != len(known)-1 {
				t.Errorf("%s with %d slots: reused %d tokens, %d without the background prompt", family, slots, warm, cold)
			}
			if len(got) == 0 || len(got) != len(want) {
				t.Fatalf("%s: %d logits, want %d", family, len(got), len(want))
			}
			for i := range want {
				if math.Abs(got[i]-want[i]) > 1e-2 {
					t.Fatalf("%s with %d slots: logit %d is %g, want %g", family, slots, i, got[i], want[i])
				}
			}
		}
	}
}
