//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type prefixProbeDecoder struct {
	*batchedMetalDecoder
	prefilled int
}

func (d *prefixProbeDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	for _, prompt := range prompts {
		d.prefilled += len(prompt)
	}
	return d.batchedMetalDecoder.Prefill(active, prompts)
}

type prefixProbeSampler struct {
	nlp.Sampler
	logits []float64
}

func (s *prefixProbeSampler) SampleWithHistory(logits []float64, history []int) int {
	s.logits = slices.Clone(logits)
	return s.Sampler.SampleWithHistory(logits, history)
}

func TestMetalSchedulerReusesIdleSlotPrefixes(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			var raw *gguf.RawFileHandle
			const ctxSize = 160
			if arch == "llama" {
				raw = mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 1,
					Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
			} else {
				var err error
				raw, err = gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { raw.Close() })
				raw.Metadata["qwen35.context_length"] = uint32(ctxSize)
			}
			open := func(reuse bool) (*BatchScheduler, *prefixProbeDecoder) {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize)
				if err != nil {
					t.Fatal(err)
				}
				probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
				scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: reuse})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				t.Cleanup(scheduler.Close)
				return scheduler, probe
			}
			warm, probe := open(true)
			cold, _ := open(false)
			run := func(s *BatchScheduler, prompt []int) (int, int, []float64) {
				t.Helper()
				sampler := &prefixProbeSampler{}
				ctx := context.Background()
				stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
				if err != nil {
					t.Fatal(err)
				}
				token, err := stream.Next(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if _, err = stream.Next(ctx); err != io.EOF {
					t.Fatalf("stream finished with %v", err)
				}
				return token, stream.CachedPromptTokens(), sampler.logits
			}
			initial := []int{8, 30, 11, 37, 21, 22, 38, 17, 25, 30, 31, 10}
			extended := slices.Clone(initial)
			for i := range 100 {
				extended = append(extended, 7+(i*3)%37)
			}
			diverging := append(slices.Clone(initial[:3]), 19, 53, 14)
			cachedOnDivergence := 0
			if arch == "llama" {
				cachedOnDivergence = 3
			}
			for i, tc := range []struct {
				prompt []int
				hit    int
			}{
				{initial, 0}, {initial, len(initial) - 1}, {extended, len(initial)},
				{diverging, cachedOnDivergence},
			} {
				prefilled := probe.prefilled
				got, reused, a := run(warm, tc.prompt)
				want, _, b := run(cold, tc.prompt)
				if reused != tc.hit || probe.prefilled-prefilled != len(tc.prompt)-1-tc.hit {
					t.Fatalf("turn %d: reused %d, prefilled %d, want %d and %d",
						i, reused, probe.prefilled-prefilled, tc.hit, len(tc.prompt)-1-tc.hit)
				}
				if got != want || len(a) == 0 || len(a) != len(b) {
					t.Fatalf("turn %d: tokens %d and %d, logits lengths %d and %d", i, got, want, len(a), len(b))
				}
				for j := range a {
					if !(math.Abs(a[j]-b[j]) <= 0.008*max(1, math.Abs(b[j]))) {
						t.Fatalf("turn %d logit %d: warm %g, cold %g", i, j, a[j], b[j])
					}
				}
			}
		})
	}
}

func TestQwenSlotRestoreUsesSavedConvolutionWindow(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewBatchedQuantMetalFromGGUF(raw, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	b := d.(*batchedMetalDecoder)
	prompt := []int{5, 9, 2, 16, 8, 3, 29, 11}
	prefix := []int32{5, 9, 2, 16, 8, 3, 29}
	read := func(seq gpudecode.BatchSequence) []float32 {
		t.Helper()
		logits, err := b.Logits([]gpudecode.BatchSequence{seq}, []int32{11})
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		out := make([]float32, logits.Cols())
		if err := logits.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		seq.(*metalBatchSequence).RememberConsumed(prompt)
		seq.Release()
		return out
	}
	seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{prefix}); err != nil {
		t.Fatal(err)
	}
	seq.RememberPrompt(prompt[:len(prompt)-1])
	otherPrompt := []int{41, 12, 31, 16}
	other := b.NewSequenceForPrompt(otherPrompt).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{other}, [][]int32{{41, 12, 31}}); err != nil {
		t.Fatal(err)
	}
	other.RememberPrompt(otherPrompt[:len(otherPrompt)-1])
	other.RememberConsumed(otherPrompt[:len(otherPrompt)-1])
	other.Release()
	want := read(seq)
	restore := func() []float32 {
		t.Helper()
		next := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if next.slot != seq.slot || next.Len() != len(prefix) {
			t.Fatal("did not restore the idle slot checkpoint")
		}
		return read(next)
	}
	compare := func(a []float32) error {
		for i, v := range a {
			if !(math.Abs(float64(v-want[i])) <= 1e-6) {
				return errors.New("restored logits differ")
			}
		}
		return nil
	}
	if err := compare(restore()); err != nil {
		t.Fatal(err)
	}
	checkpoint := &b.prefixes[seq.slot].state
	data := make([]float32, checkpoint.n)
	if err := checkpoint.b.DownloadF32(data); err != nil {
		t.Fatal(err)
	}
	state, window := b.model.qwen35.checkpointSizes()
	for i := state; i < state+window; i++ {
		data[i] = 0.5
	}
	if err := checkpoint.b.UploadF32(data); err != nil {
		t.Fatal(err)
	}
	if compare(restore()) == nil {
		t.Fatal("corrupting the saved convolution window did not change the logits")
	}
}
