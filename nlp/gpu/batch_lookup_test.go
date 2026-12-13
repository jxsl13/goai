package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type lookupTestDecoder struct{ schedulerTestDecoder }

func (*lookupTestDecoder) supportsLookup() bool { return true }

func (d *lookupTestDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	out := make([]int32, len(prompts))
	for i, prompt := range prompts {
		active[i].(*schedulerTestSequence).pos += len(prompt)
		out[i] = prompt[len(prompt)-1] + 1
	}
	return out, nil
}

func (d *lookupTestDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) ([]int, error) {
	indices := make([]int32, len(window))
	for i, token := range window {
		indices[i] = int32(token + 1)
	}
	out := acceptLookupRows(nil, window, indices)
	seq.(*schedulerTestSequence).pos += len(out)
	return out, nil
}

func TestBatchSchedulerLookupStreamsVerifiedPrefix(t *testing.T) {
	sch, err := NewBatchScheduler(&lookupTestDecoder{schedulerTestDecoder{slots: 1}}, BatchSchedulerConfig{Speculative: SpeculativePromptLookup})
	if err != nil {
		t.Fatal(err)
	}
	defer sch.Close()
	// The draft repeats 5 through 9 and then predicts 42 instead of 10.
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 1, 2, 3}
	for _, disable := range []bool{false, true} {
		ctx := context.Background()
		stream, err := sch.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 16,
			DisableSpeculation: disable, Options: []nlp.GenerateOption{nlp.WithEOS(7)}})
		if err != nil {
			t.Fatal(err)
		}
		var got []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, token)
		}
		if want := []int{4, 5, 6, 7}; !slices.Equal(got, want) {
			t.Fatalf("lookup disabled=%t: got %v, want %v", disable, got, want)
		}
		stats := stream.SpeculationStats()
		if disable && stats.Proposed != 0 || !disable && (stats.Proposed <= stats.Accepted || stats.Accepted != 3) {
			t.Fatalf("lookup disabled=%t: unexpected stats %+v", disable, stats)
		}
	}
}
