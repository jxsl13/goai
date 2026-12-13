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
