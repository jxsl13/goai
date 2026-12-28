//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

type mergedPassProbe struct {
	*batchedMetalDecoder
	rows []int
}

func (d *mergedPassProbe) prefillMergedExperts(seq gpudecode.BatchSequence, prompt []int32, chunk int) error {
	d.rows = append(d.rows, len(prompt))
	return d.batchedMetalDecoder.prefillMergedExperts(seq, prompt, chunk)
}

func TestMergedExpertPrefillMatchesChunks(t *testing.T) {
	t.Run("resident", func(t *testing.T) { testMergedExpertPrefill(t, 0) })
	t.Run("streamed", func(t *testing.T) { testMergedExpertPrefill(t, 9) })
}

func testMergedExpertPrefill(t *testing.T, slots int) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize, chunk = 1200, 128
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	raw.Metadata["qwen35moe.context_length"] = uint32(ctxSize)
	open := func(merge int) (*BatchScheduler, *mergedPassProbe) {
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, ctxSize, WithMetalKVPoolTokens(2*ctxSize), WithMetalExpertStream(slots))
		if err != nil {
			t.Fatal(err)
		}
		probe := &mergedPassProbe{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
		s, err := NewBatchScheduler(probe, BatchSchedulerConfig{PrefillBatch: chunk, MergedPrefill: merge, ReusePrompt: true, CheckpointInterval: 512})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		t.Cleanup(s.Close)
		return s, probe
	}
	plain, none := open(0)
	merged, probe := open(4 * chunk)
	run := func(s *BatchScheduler, prompt []int) ([]float64, []int) {
		t.Helper()
		sampler := new(prefixProbeSampler)
		ctx := context.Background()
		stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 4, Sampler: sampler})
		if err != nil {
			t.Fatal(err)
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if err == io.EOF {
				return sampler.logits, append(out, stream.CachedPromptTokens())
			}
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, token)
		}
	}
	prompt := make([]int, 1100)
	for i := range prompt {
		prompt[i] = 7 + (i*i+3*i)%37
	}
	cached := 0
	for i, n := range []int{257, 385, 641, 700, 1100} {
		// Diverge halfway from the first text to restore a checkpoint.
		first := append([]int{40 + i}, prompt[1:n]...)
		second := slices.Clone(first)
		for j := n / 2; j < n; j++ {
			second[j] = 7 + (j*5+i)%37
		}
		for _, text := range [][]int{first, second} {
			wantLogits, want := run(plain, text)
			logits, got := run(merged, text)
			if !slices.Equal(got, want) || !slices.Equal(logits, wantLogits) {
				t.Fatalf("%d tokens: merged prefill changed the output or cache hit: %v, want %v", n, got, want)
			}
			cached += got[len(got)-1]
		}
	}
	if len(none.rows) != 0 || !slices.Contains(probe.rows, 4*chunk) || !slices.Contains(probe.rows, 2*chunk) || cached == 0 {
		t.Fatalf("merged passes %v, without merging %v, %d cached tokens", probe.rows, none.rows, cached)
	}
}

func TestMergedExpertPrefillRejectsPartialChunks(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, paged := range []bool{false, true} {
		var options []MetalBatchOption
		if paged {
			options = append(options, WithMetalKVPoolTokens(128))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 64, options...)
		if err != nil {
			t.Fatal(err)
		}
		b := dec.(*batchedMetalDecoder)
		seq := b.NewSequence()
		if got := b.canMergeExperts(seq, 32); got != paged {
			t.Errorf("paged=%v: canMergeExperts = %v", paged, got)
		}
		// Separate chunks this small would not use grouped expert products.
		if b.canMergeExperts(seq, 31) {
			t.Error("merged chunks of 31 rows")
		}
		experts := b.model.nExperts
		b.model.nExperts = 32*b.model.topK/groupedExpertLoad + 1
		if b.canMergeExperts(seq, 32) {
			t.Errorf("merged chunks of 32 rows with %d experts", b.model.nExperts)
		}
		b.model.nExperts = experts
		if paged {
			for _, rows := range []int{0, 12, 72} {
				if err := b.prefillMergedExperts(seq, make([]int32, rows), 8); err == nil {
					t.Errorf("accepted %d rows", rows)
				}
			}
			if err := b.prefillMergedExperts(seq, []int32{1, 2, 3, int32(b.model.v)}, 2); err == nil {
				t.Error("accepted a token outside the vocabulary")
			}
			if seq.Len() != 0 {
				t.Errorf("rejected prompts advanced the sequence to %d", seq.Len())
			}
		}
		seq.Release()
		dec.Close()
	}
}
