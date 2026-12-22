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

func TestBatchedQwen35MetalMTPMaintainsDraftAndPromptState(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		name  string
		write func(testing.TB) string
		dim   int
	}{
		{"dense", testutil.WriteQwen35GGUF, testutil.Qwen35Fixture.Dim},
		{"routed", testutil.WriteQwen35MoEGGUF, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := gguf.OpenRawModel(tc.write(t))
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, tc.dim); err != nil {
				t.Fatal(err)
			}
			const slots = 3
			dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, 32)
			if err != nil {
				t.Fatal(err)
			}
			scheduler, err := NewBatchScheduler(dec, BatchSchedulerConfig{
				ReusePrompt: true, Speculative: SpeculativeMTP, PrefillChunk: 2, TokenBudget: 6,
			})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			defer scheduler.Close()

			prompts := [][]int{{3, 17, 42, 5, 63, 0, 29}, {11, 12, 4, 22, 6}, {18}}
			ctx := context.Background()
			run := func(disable bool, warm bool) [][]int {
				t.Helper()
				streams := make([]*BatchStream, slots)
				for i, prompt := range prompts {
					streams[i], err = scheduler.Submit(ctx, BatchRequest{
						Prompt: prompt, MaxNew: 7, DisableSpeculation: disable,
					})
					if err != nil {
						t.Fatal(err)
					}
				}
				out := make([][]int, slots)
				for i, stream := range streams {
					for {
						token, err := stream.Next(ctx)
						if err == io.EOF {
							break
						}
						if err != nil {
							t.Fatal(err)
						}
						out[i] = append(out[i], token)
					}
					stats := stream.SpeculationStats()
					if disable && stats.Proposed != 0 || !disable && stats.Proposed < 2 {
						t.Errorf("slot %d MTP disabled=%t: stats %+v", i, disable, stats)
					}
					if warm && stream.CachedPromptTokens() != len(prompts[i])-1 {
						t.Errorf("slot %d reused %d tokens, want %d", i, stream.CachedPromptTokens(), len(prompts[i])-1)
					}
				}
				return out
			}
			ordinary := run(true, false)
			for i, got := range [][][]int{run(false, false), run(false, true)} {
				for slot := range got {
					if !slices.Equal(got[slot], ordinary[slot]) {
						t.Fatalf("MTP run %d slot %d: got %v, ordinary %v", i, slot, got[slot], ordinary[slot])
					}
				}
			}
		})
	}
}

func TestBatchedQwen35MetalMTPDraftsForSeveralSlots(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, testutil.Qwen35Fixture.Dim); err != nil {
		t.Fatal(err)
	}
	model, err := NewBatchedQuantMetalFromGGUF(raw, 3, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	b := model.(*batchedMetalDecoder)
	if err := b.enableMTP(); err != nil {
		t.Fatal(err)
	}
	active := []gpudecode.BatchSequence{
		b.newSequenceForMTP(nil), b.newSequenceForMTP(nil), b.NewSequence(),
	}
	prompts := [][]int32{{5, 6, 8}, {4, 17, 1, 24}, {11, 16, 5}}
	if _, err := b.Prefill(active, prompts); err != nil {
		t.Fatal(err)
	}
	out, proposed, err := b.verifyMTP(active, []int32{20, 9, 18}, []bool{true, true, false})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(proposed, []bool{true, true, false}) {
		t.Fatalf("grouped proposals: got %v", proposed)
	}
	for i, seq := range active {
		if got, want := seq.Len(), len(prompts[i])+len(out[i]); got != want {
			t.Fatalf("slot %d: committed %d tokens, want %d", i, got, want)
		}
	}
}

func TestBatchedQwen35MetalMTPRequiresDraftHead(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativeMTP})
	if err == nil {
		scheduler.Close()
		t.Fatal("enabled MTP on a checkpoint without a draft head")
	}
	dec.Close()
}

func TestBatchedQwen35MetalMTPBranchScores(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		name  string
		write func(testing.TB) string
		dim   int
	}{
		{"dense", testutil.WriteQwen35GGUF, testutil.Qwen35Fixture.Dim},
		{"routed", testutil.WriteQwen35MoEGGUF, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := gguf.OpenRawModel(tc.write(t))
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, tc.dim); err != nil {
				t.Fatal(err)
			}
			model, err := NewBatchedQuantMetalFromGGUF(raw, 2, 2*sharedPromptBlock)
			if err != nil {
				t.Fatal(err)
			}
			defer model.Close()
			b := model.(*batchedMetalDecoder)
			if err := b.enableMTP(); err != nil {
				t.Fatal(err)
			}
			// Keep slot zero occupied. Both carry rows must come from slot one.
			defer b.NewSequence().Release()
			prefill := func(s *metalBatchSequence, ids ...int32) {
				t.Helper()
				if _, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{ids}); err != nil {
					t.Fatal(err)
				}
			}
			read := func(logits buffer, n int) []float32 {
				t.Helper()
				values := make([]float32, n)
				if err := logits.DownloadF32(values); err != nil {
					t.Fatal(err)
				}
				return values
			}
			scores := func(s *metalBatchSequence) []float32 {
				t.Helper()
				prefill(s, 12, 4)
				target := read(b.model.logits.b, b.model.v)
				d := b.mtp.draft
				var batch metalLookupBatch
				batch.append(s, []int{9}, uint32(s.slot*d.maxLen*d.kvDim))
				if _, err := b.mtp.predict(&batch); err != nil {
					t.Fatal(err)
				}
				return append(target, read(d.logits.b, d.v)...)
			}
			const boundary = sharedPromptBlock
			prefix := make([]int, boundary, boundary)
			rows := make([]int32, boundary)
			for i := range prefix {
				prefix[i] = (7*i + 3) % 23
				rows[i] = int32(prefix[i])
			}
			suffix := func(ids ...int) []int { return append(slices.Clone(prefix), ids...) }
			first := b.newSequenceForMTP(nil).(*metalBatchSequence)
			prefill(first, rows...)
			carry := func() []float32 { return read(b.mtp.tail, 4*b.model.d)[2*b.model.d:] }
			expectedCarry := carry()
			step := batchIteration{checkpointSpacing: boundary, groups: [][]int32{rows}, prefill: []*scheduledBatchRequest{{seq: first, history: suffix(19, 8, 10), mtp: true, reusePrompt: true}}}
			step.advancePrefill(0)
			prefill(first, 19, 8)
			first.RememberPrompt(suffix(19, 8))
			prefill(first, 10)
			first.RememberConsumed(suffix(19, 8, 10))
			first.Release()
			branch := b.newSequenceForMTP(suffix(12, 4, 9)).(*metalBatchSequence)
			if branch.Len() != boundary || branch.mtp.position != boundary {
				t.Fatalf("unpaired branch at target %d, draft %d", branch.Len(), branch.mtp.position)
			}
			if !slices.Equal(carry(), expectedCarry) {
				t.Fatal("restored draft carry differs from saved boundary")
			}
			got := scores(branch)
			branch.Release()
			cold := b.newSequenceForMTP(nil).(*metalBatchSequence)
			prefill(cold, rows...)
			if want := scores(cold); !slices.Equal(got, want) {
				t.Fatal("restored target or draft logits differ from cold prefill")
			}
			cold.Release()
			plain := b.NewSequenceForPrompt(prefix).(*metalBatchSequence)
			prefill(plain, rows...)
			plain.rememberBlockPrefix(prefix, periodicCheckpoint)
			prefill(plain, 19)
			plain.RememberConsumed(suffix(19))
			plain.Release()
			miss := b.newSequenceForMTP(suffix(12)).(*metalBatchSequence)
			if miss.Len() != 0 {
				t.Fatalf("reused %d target-only rows for MTP", miss.Len())
			}
			miss.Release()
		})
	}
}
