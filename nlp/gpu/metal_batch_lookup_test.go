//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQwenMetalSchedulerLookupMatchesOrdinary(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct{ slots, pool int }{{1, 0}, {4, 0}, {1, 128}, {4, 512}} {
		t.Run(fmt.Sprintf("%d-slots-pool-%d", tc.slots, tc.pool), func(t *testing.T) {
			slots := tc.slots
			if tc.pool > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				t.Skip("requires argument-buffer Metal KV")
			}
			raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { raw.Close() })
			raw.Metadata["qwen35.context_length"] = uint32(128)

			var dec gpudecode.BatchedLlama
			if slots == 1 && tc.pool == 0 {
				dec, err = NewSingleMetalBatchDecoder(raw, 128)
			} else {
				dec, err = NewBatchedQuantMetalFromGGUF(raw, slots, 128, WithMetalKVPoolTokens(tc.pool))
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
		})
	}
}

func TestMetalGroupedLookupRestoresOnlyRejectedSlots(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		arch string
		pool int
	}{{"llama", 0}, {"qwen35", 0}, {"llama", 192}, {"qwen35", 192}} {
		t.Run(fmt.Sprintf("%s-pool-%d", tc.arch, tc.pool), func(t *testing.T) {
			if tc.pool > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				t.Skip("requires argument-buffer Metal KV")
			}
			var raw *gguf.RawFileHandle
			if tc.arch == "llama" {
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
			if tc.pool > 0 {
				for i := range prompts {
					prompts[i] = append(make([]int32, 31-len(prompts[i])), prompts[i]...)
				}
			}
			open := func() (*batchedMetalDecoder, []gpudecode.BatchSequence) {
				t.Helper()
				out, err := NewBatchedQuantMetalFromGGUF(raw, len(prompts), 64, WithMetalKVPoolTokens(tc.pool))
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

func TestMetalLookupFullWindow(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		for _, pool := range []int{0, 256} {
			t.Run(fmt.Sprintf("%s-pool-%d", arch, pool), func(t *testing.T) {
				raw := batchPrefixFixture(t, arch, 128)
				dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(pool))
				if err != nil {
					t.Fatal(err)
				}
				defer dec.Close()
				b := dec.(*batchedMetalDecoder)
				a, ref := b.NewSequence(), b.NewSequence()
				defer a.Release()
				defer ref.Release()
				if _, err := b.Prefill([]gpudecode.BatchSequence{a, ref}, [][]int32{{1, 2, 3}, {1, 2, 3}}); err != nil {
					t.Fatal(err)
				}
				next, err := b.Decode([]gpudecode.BatchSequence{ref}, []int32{4})
				if err != nil {
					t.Fatal(err)
				}
				window := make([]int, batchedLookupRows)
				window[0], window[1] = 4, (int(next[0])+1)%b.model.v
				got, err := b.verifyLookup(a, window)
				if err != nil || len(got) != 1 || got[0] != int(next[0]) || a.Len() != ref.Len() {
					t.Fatalf("wide rejected draft: %v %v", got, err)
				}
				follow, err := b.Decode([]gpudecode.BatchSequence{a, ref}, []int32{5, 5})
				if err != nil || follow[0] != follow[1] {
					t.Fatalf("after rollback: %v %v", follow, err)
				}
			})
		}
	}
}
