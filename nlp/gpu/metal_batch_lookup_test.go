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
