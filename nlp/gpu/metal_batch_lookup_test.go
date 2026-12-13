//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQwenMetalSchedulerLookupMatchesOrdinary(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, slots := range []int{1, 4} {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { raw.Close() })
		raw.Metadata["qwen35.context_length"] = uint32(128)

		var dec gpudecode.BatchedLlama
		if slots == 1 {
			dec, err = NewSingleMetalBatchDecoder(raw, 128)
		} else {
			dec, err = NewBatchedQuantMetalFromGGUF(raw, slots, 128)
		}
		if err != nil {
			t.Fatal(err)
		}
		sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{
			ReusePrompt: true, Speculative: SpeculativePromptLookup,
		})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		t.Cleanup(sch.Close)
		prompt := make([]int, 67)
		for i := range prompt {
			prompt[i] = i % testutil.Qwen35Fixture.Vocab
		}
		ctx := context.Background()
		run := func(disable bool) ([]int, int) {
			t.Helper()
			stream, err := sch.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 12, DisableSpeculation: disable})
			if err != nil {
				t.Fatal(err)
			}
			var out []int
			for {
				token, err := stream.Next(ctx)
				if err == io.EOF {
					break
				}
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, token)
			}
			return out, stream.SpeculationStats().Proposed
		}
		ordinary, offProposed := run(true)
		verified, onProposed := run(false)
		if offProposed != 0 || onProposed <= 0 || !slices.Equal(ordinary, verified) {
			t.Fatalf("%d slots: ordinary %v (%d proposals), speculative %v (%d proposals)", slots, ordinary, offProposed, verified, onProposed)
		}
	}
}

func TestMetalGroupedLookupRestoresOnlyRejectedSlots(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			var raw *gguf.RawFileHandle
			if arch == "llama" {
				raw = mappedLlamaFixture(t)
			} else {
				var err error
				raw, err = gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { raw.Close() })
			}

			prompts := [][]int32{{5, 6, 8, 2, 1, 25, 16}, {7, 9, 3}, {21, 17, 9, 2, 4}}
			open := func() (*batchedMetalDecoder, []gpudecode.BatchSequence) {
				t.Helper()
				out, err := NewBatchedQuantMetalFromGGUF(raw, len(prompts), 32)
				if err != nil {
					t.Fatal(err)
				}
				batch := out.(*batchedMetalDecoder)
				t.Cleanup(batch.Close)
				active := make([]gpudecode.BatchSequence, len(prompts))
				for i := range active {
					active[i] = batch.NewSequence()
				}
				if _, err := batch.Prefill(active, prompts); err != nil {
					t.Fatal(err)
				}
				return batch, active
			}
			grouped, active := open()
			ordinary, reference := open()
			var windows [][]int
			var want [][]int
			for i, steps := range []int{4, 2, 1} {
				token := int32(11 + i)
				window := []int{int(token)}
				var verified []int
				for range steps {
					pick, err := ordinary.Decode(reference[i:i+1], []int32{token})
					if err != nil {
						t.Fatal(err)
					}
					token = pick[0]
					verified = append(verified, int(token))
					window = append(window, int(token))
				}
				if i == 1 {
					// Keep the first draft token, reject the second, and
					// discard the recurrent changes made by both extra rows.
					window[len(window)-1] = (window[len(window)-1] + 1) % grouped.model.v
					window = append(window, 11)
				} else {
					window = window[:len(window)-1]
				}
				windows = append(windows, window)
				want = append(want, verified)
			}
			got, err := grouped.verifyLookupBatch(active, windows)
			if err != nil {
				t.Fatal(err)
			}
			next := make([]int32, len(active))
			for i := range active {
				if !slices.Equal(got[i], want[i]) || active[i].Len() != reference[i].Len() {
					t.Fatalf("slot %d: verified %v at %d, want %v at %d", i, got[i], active[i].Len(), want[i], reference[i].Len())
				}
				next[i] = int32(want[i][len(want[i])-1])
			}
			read := func(b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) []float32 {
				t.Helper()
				logits, err := b.Logits(seqs, next)
				if err != nil {
					t.Fatal(err)
				}
				defer logits.Free()
				data := make([]float32, logits.Rows()*logits.Cols())
				if err := logits.DownloadF32(data); err != nil {
					t.Fatal(err)
				}
				return data
			}
			values, expected := read(grouped, active), read(ordinary, reference)
			for i, v := range values {
				if !(math.Abs(float64(v-expected[i])) <= 0.008*max(1, math.Abs(float64(expected[i])))) {
					t.Fatalf("post-rollback logit %d: got %g, want %g", i, v, expected[i])
				}
			}
		})
	}
}
