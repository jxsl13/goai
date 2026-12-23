//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestQueuedConversationsReducePrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const count, shared = 12, 64
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			raw := batchPrefixFixture(t, arch, 96)
			run := func(queued bool) (int, [][]float64) {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 96, WithMetalKVPoolTokens(96))
				if err != nil {
					t.Fatal(err)
				}
				d := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
				s, err := newBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 32, PrefillChunk: 32, CheckpointInterval: 32})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				// Start the queued run after all clients have arrived. The reference
				// drains each request before submitting the next, enforcing FIFO.
				if !queued {
					go s.run()
				}
				streams := make([]*BatchStream, count)
				samplers := make([]prefixProbeSampler, count)
				drain := func(st *BatchStream) {
					t.Helper()
					if _, err := st.Next(t.Context()); err != nil {
						t.Fatal(err)
					}
					if _, err := st.Next(t.Context()); err != io.EOF {
						t.Fatal(err)
					}
				}
				for i := range count {
					prompt := make([]int, shared+5)
					for j := range shared {
						prompt[j] = 1 + (j*13+i%2)%61
					}
					for j := shared; j < len(prompt); j++ {
						prompt[j] = 16 + i + j - shared
					}
					streams[i], err = s.Submit(context.Background(), BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: &samplers[i]})
					if err != nil {
						t.Fatal(err)
					}
					if !queued {
						drain(streams[i])
					}
				}
				if queued {
					go s.run()
					for _, stream := range streams {
						drain(stream)
					}
				}
				s.Close()
				scores := make([][]float64, count)
				for i := range samplers {
					scores[i] = samplers[i].logits
				}
				return d.prefilled, scores
			}
			fifo, want := run(false)
			ordered, got := run(true)
			if fifo-ordered != (count-2)*shared {
				t.Fatalf("evaluated rows FIFO=%d ordered=%d", fifo, ordered)
			}
			for i := range got {
				if len(got[i]) == 0 || !slices.Equal(got[i], want[i]) {
					t.Fatalf("request %d logits differ from FIFO", i)
				}
			}
		})
	}
}

func TestQueueBypassesHeadThatCannotFitPagedKV(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "llama", 128)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(128))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	s, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	submit := func(id, n int) *scheduledBatchRequest {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = id
		}
		_, err := s.Submit(t.Context(), BatchRequest{Prompt: ids, MaxNew: 1})
		if err != nil {
			t.Fatal(err)
		}
		return s.waiting[len(s.waiting)-1]
	}
	var step batchIteration
	first := submit(1, 80)
	running := s.admit(&step, nil)
	large, small := submit(2, 96), submit(3, 16)
	running = s.admit(&step, running)
	if len(running) != 2 || running[0] != first || running[1] != small || len(s.waiting) != 1 || s.waiting[0] != large {
		t.Fatal("failed to fill the spare slot with the fitting prompt")
	}
	for _, r := range running {
		r.finish(nil)
	}
	running = s.admit(&step, nil)
	if len(running) != 1 || running[0] != large {
		t.Fatal("large prompt did not take the drained pool")
	}
	large.finish(nil)
}
