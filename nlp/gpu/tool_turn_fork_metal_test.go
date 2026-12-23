//go:build darwin && cgo

package gpu

import (
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

// Two clients can continue from different points in one idle slot's history.
// Starting at its partial prompt checkpoint must leave the later conversation
// usable when there is an empty slot and room for the fork.
func TestPrivatePromptForkKeepsLiveContinuation(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const capacity = 128
	raw := batchPrefixFixture(t, "qwen35", capacity)
	prior := make([]int, 45)
	for i := range prior {
		prior[i] = 4 + i%29
	}

	run := func(t *testing.T, fork bool, slots, poolRows int) (int, []float64) {
		t.Helper()
		d, err := NewBatchedQuantMetalFromGGUF(raw, slots, capacity, WithMetalKVPoolTokens(poolRows))
		if err != nil {
			t.Fatal(err)
		}
		s, err := NewBatchScheduler(d, BatchSchedulerConfig{
			ReusePrompt: true, TokenBudget: 32, PrefillBatch: 32, PrefillChunk: 32, CheckpointInterval: 32,
		})
		if err != nil {
			d.Close()
			t.Fatal(err)
		}
		defer s.Close()
		drain := func(req BatchRequest) ([]int, int) {
			t.Helper()
			stream, err := s.Submit(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			var ids []int
			for {
				id, err := stream.Next(t.Context())
				if err == io.EOF {
					break
				}
				if err != nil {
					t.Fatal(err)
				}
				ids = append(ids, id)
			}
			return ids, stream.CachedPromptTokens()
		}
		reply, _ := drain(BatchRequest{Prompt: prior, MaxNew: 5})
		if len(reply) != 5 {
			t.Fatalf("seed generated %d tokens", len(reply))
		}
		if fork {
			branch := append(slices.Clone(prior[:len(prior)-1]), 44, 45, 46, 47)
			if _, cached := drain(BatchRequest{Prompt: branch, MaxNew: 1}); cached != len(prior)-1 {
				t.Fatalf("fork restored %d rows, want %d", cached, len(prior)-1)
			}
		}
		continuation := append(slices.Clone(prior), reply...)
		continuation = append(continuation, 8, 9)
		var probe prefixProbeSampler
		_, cached := drain(BatchRequest{Prompt: continuation, MaxNew: 1, Sampler: &probe})
		return cached, probe.logits
	}
	for _, tc := range []struct {
		name     string
		slots    int
		poolRows int
		wantFork bool
	}{
		{"empty slot", 2, 2 * capacity, true},
		{"one slot", 1, capacity, false},
		{"no free tail page", 2, 64, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			want, logits := run(t, false, tc.slots, tc.poolRows)
			got, actual := run(t, true, tc.slots, tc.poolRows)
			if want != len(prior)+4 || (tc.wantFork && got != want) {
				t.Fatalf("restored %d rows after fork, control %d", got, want)
			}
			if len(logits) == 0 || !slices.Equal(actual, logits) {
				t.Fatal("continuation logits differ from the unbranched control")
			}
		})
	}
}
