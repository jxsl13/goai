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

type groupedLookupTestDecoder struct {
	lookupTestDecoder
	calls int
	rows  int
}

func (d *groupedLookupTestDecoder) lookupBatchCapacity() int { return 2 }

func (d *groupedLookupTestDecoder) verifyLookupBatch(active []gpudecode.BatchSequence, windows [][]int) ([][]int, error) {
	d.calls++
	out := make([][]int, len(windows))
	for i, window := range windows {
		d.rows += len(window)
		verified, err := d.verifyLookup(active[i], window)
		if err != nil {
			return nil, err
		}
		out[i] = verified
	}
	return out, nil
}

func TestGroupedLookupSharesOneForward(t *testing.T) {
	dec := &groupedLookupTestDecoder{lookupTestDecoder: lookupTestDecoder{schedulerTestDecoder{slots: 2}}}
	b := batchIteration{tokenBudget: 6, observeDecode: func(DecodeTiming) {
		t.Error("speculative verification contributed an ordinary decode timing")
	}}
	for i := range 2 {
		history := []int{1 + i, 2 + i, 3 + i, 4 + i, 5 + i, 6 + i, 7 + i, 1 + i, 2 + i, 3 + i}
		seq := dec.NewSequence().(*schedulerTestSequence)
		seq.pos = len(history) - 1
		b.seqs = append(b.seqs, seq)
		b.tokens = append(b.tokens, int32(history[seq.pos]))
		b.ready = append(b.ready, &scheduledBatchRequest{
			ctx: context.Background(), seq: seq, history: history, pos: seq.pos, promptLen: 7,
			end: 24, lookup: new(promptLookupGate), stream: &BatchStream{tokens: make(chan BatchToken, servingDraftTokens+1)},
		})
	}
	used, err := b.groupedLookupStep(dec, dec, SpeculativePromptLookup)
	if err != nil || !used {
		t.Fatalf("grouped verification used=%t, err=%v", used, err)
	}
	if dec.calls != 1 || dec.rows != b.tokenBudget {
		t.Fatalf("got %d forwards of %d total rows with budget %d", dec.calls, dec.rows, b.tokenBudget)
	}
	for i, r := range b.ready {
		if got := (<-r.stream.tokens).ID; got != 4+i || r.seq.Len() != r.pos {
			t.Fatalf("request %d emitted %d and advanced to %d, sequence at %d", i, got, r.pos, r.seq.Len())
		}
	}
}

func TestLookupLoadPauseClearsDraftConfidence(t *testing.T) {
	r := &scheduledBatchRequest{
		history: make([]int, 20), promptLen: 16,
		lookup: &promptLookupGate{armed: true, shadow: []int{1, 2}, confirmed: 5},
	}
	if mode := pauseLookupUnderLoad([]*scheduledBatchRequest{r}); mode != SpeculativeOff {
		t.Fatalf("mode under load = %q", mode)
	}
	gate := r.lookup
	if gate.armed || len(gate.shadow) != 0 || gate.confirmed != 0 || gate.needsLookup(4+batchedLookupRecovery-1) {
		t.Fatalf("retained speculative confidence after load pause: %+v", gate)
	}
	if !gate.needsLookup(4 + batchedLookupRecovery) {
		t.Fatal("lookup did not resume probing after the recovery tokens")
	}
}

func TestAdaptiveLookupEvidence(t *testing.T) {
	// A short match in generated text should not launch a speculative
	// window. Explicit lookup and an already profitable gate may use it.
	r := &scheduledBatchRequest{history: []int{9, 1, 2, 3, 4, 5, 1, 2}, promptLen: 1, lookup: new(promptLookupGate)}
	if draft := r.lookupDraft(4, true); len(draft) != 0 || len(r.lookup.shadow) != 0 {
		t.Fatal("short generated match started a probe")
	}
	if draft := r.lookupDraft(4, false); !slices.Equal(draft, []int{3, 4, 5, 1}) {
		t.Fatalf("explicit draft = %v", draft)
	}
	r.lookup.armed = true
	if draft := r.lookupDraft(4, true); !slices.Equal(draft, []int{3, 4, 5, 1}) {
		t.Fatalf("armed draft = %v", draft)
	}
	for _, history := range [][]int{
		{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6},
		append(append([]int{1, 2}, make([]int, servingDraftTokens)...), 1, 2),
	} {
		r.history = history
		r.promptLen = len(history) - 2
		r.lookup = new(promptLookupGate)
		if draft := r.lookupDraft(4, true); len(draft) != 0 || len(r.lookup.shadow) != 4 {
			t.Fatalf("expected a shadow probe for %v", history)
		}
	}
}

func TestGroupedLookupObservesOrdinaryFallback(t *testing.T) {
	dec := &groupedLookupTestDecoder{lookupTestDecoder: lookupTestDecoder{schedulerTestDecoder{slots: 2}}}
	var samples []DecodeTiming
	b := batchIteration{tokenBudget: 8, observeDecode: func(s DecodeTiming) { samples = append(samples, s) }}
	for _, history := range [][]int{{1, 2, 3}, {4, 5, 6, 7}} {
		seq := dec.NewSequence().(*schedulerTestSequence)
		seq.pos = len(history) - 1
		b.seqs = append(b.seqs, seq)
		b.tokens = append(b.tokens, int32(history[seq.pos]))
		b.ready = append(b.ready, &scheduledBatchRequest{
			ctx: t.Context(), seq: seq, history: history, pos: seq.pos, promptLen: len(history),
			end: 16, lookup: new(promptLookupGate), stream: &BatchStream{tokens: make(chan BatchToken, servingDraftTokens+1)},
		})
	}
	used, err := b.groupedLookupStep(dec, dec, SpeculativeAuto)
	if err != nil || !used || dec.calls != 0 {
		t.Fatalf("ordinary fallback used=%t, verifications=%d, error=%v", used, dec.calls, err)
	}
	if len(samples) != 1 || samples[0].Streams != 2 || samples[0].KVTokens != 5 || samples[0].Step <= 0 {
		t.Fatalf("expected one pre-decode timing with five KV tokens, got %+v", samples)
	}
}
