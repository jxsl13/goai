package gpu

import (
	"context"
	"errors"
	"fmt"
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

func TestSimpleDraft(t *testing.T) {
	// The last two tokens match at offsets 1 and 5. The nearest match wins
	// even when an older occurrence is needed to meet the hit count.
	history := []int{0, 1, 2, 8, 9, 1, 2, 3, 4, 5, 6, 1, 2}
	for _, tc := range []struct {
		name    string
		history []int
		config  NgramLookup
		limit   int
		want    []int
	}{
		{"nearest", history, NgramLookup{Size: 2, Draft: 4, MinHits: 1}, 10, []int{3, 4, 5, 6}},
		{"count", history, NgramLookup{Size: 2, Draft: 4, MinHits: 2}, 10, []int{3, 4, 5, 6}},
		{"missing", history, NgramLookup{Size: 2, Draft: 4, MinHits: 3}, 10, nil},
		{"budget", history, NgramLookup{Size: 2, Draft: 4, MinHits: 1}, 1, []int{3}},
		{"longer key", history, NgramLookup{Size: 3, Draft: 4, MinHits: 1}, 10, nil},
		{"skip initial", []int{1, 2, 3, 4, 5, 6, 7, 8, 1, 2}, NgramLookup{Size: 2, Draft: 3, MinHits: 1}, 5, nil},
		{"short history", []int{0, 1, 2, 3, 4, 1, 2}, NgramLookup{Size: 2, Draft: 3, MinHits: 1}, 5, nil},
		{"short continuation", []int{0, 1, 2, 3, 4, 5, 1, 2, 1, 2}, NgramLookup{Size: 2, Draft: 3, MinHits: 1}, 5, nil},
		{"exclude sample", []int{0, 1, 2, 3, 4, 5, 6, 7, 1, 2}, NgramLookup{Size: 2, Draft: 5, MinHits: 1}, 6, []int{3, 4, 5, 6, 7}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.config.simpleDraft(tc.history, tc.limit)
			if !slices.Equal(got, tc.want) || cap(got) != len(got) {
				t.Fatalf("got %v cap %d, want %v", got, cap(got), tc.want)
			}
		})
	}
}

func TestFixedLookupScheduler(t *testing.T) {
	for _, mode := range []NgramMode{NgramSimple, NgramMapK, NgramMapK4V} {
		t.Run(fmt.Sprintf("mode=%d", mode), func(t *testing.T) {
			for _, hits := range []int{1, 2} {
				sch, err := NewBatchScheduler(&lookupTestDecoder{schedulerTestDecoder{slots: 1}}, BatchSchedulerConfig{
					Speculative: SpeculativePromptLookup, Ngram: NgramLookup{Size: 2, Draft: 3, MinHits: hits, Mode: mode},
				})
				if err != nil {
					t.Fatal(err)
				}
				defer sch.Close()
				stream, err := sch.Submit(t.Context(), BatchRequest{Prompt: []int{0, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, MaxNew: 5})
				if err != nil {
					t.Fatal(err)
				}
				for want := 4; want <= 8; want++ {
					tok, err := stream.Next(t.Context())
					if err != nil || tok != want {
						t.Fatalf("hits %d: got %v, %v, want %d", hits, tok, err, want)
					}
				}
				if _, err := stream.Next(t.Context()); !errors.Is(err, io.EOF) {
					t.Fatal(err)
				}
				stats := stream.SpeculationStats()
				if hits == 1 && (stats.Proposed != 3 || stats.Accepted != 3) || hits == 2 && stats.Proposed != 0 {
					t.Fatalf("hits %d: %+v", hits, stats)
				}
			}
		})
	}
}

func TestRejectInvalidNgramLookup(t *testing.T) {
	for _, c := range []NgramLookup{
		{Size: -1, Draft: 2, MinHits: 1},
		{Size: 1025, Draft: 2, MinHits: 1},
		{Size: 1, Draft: 0, MinHits: 1},
		{Size: 1, Draft: 1025, MinHits: 1},
		{Size: 1, Draft: 1, MinHits: 0},
		{Mode: NgramMapK},
		{Size: 1, Draft: 1, MinHits: 1, Mode: 99},
		{Mode: NgramMod, Size: 2, MinDraft: -1, Draft: 4},
		{Mode: NgramMod, Size: 2, MinDraft: 1025, Draft: 4},
		{Mode: NgramMod, Size: 2, MinHits: 1, Draft: 4},
		{Mode: NgramSimple, Size: 2, MinHits: 1, MinDraft: 1, Draft: 4},
	} {
		if _, err := newBatchScheduler(&lookupTestDecoder{}, BatchSchedulerConfig{Speculative: SpeculativePromptLookup, Ngram: c}); err == nil {
			t.Fatalf("accepted %+v", c)
		}
	}
}

func ExampleNgramLookup() {
	cfg := BatchSchedulerConfig{
		Speculative: SpeculativePromptLookup,
		Ngram:       NgramLookup{Size: 2, Draft: 3, MinHits: 1},
	}
	scheduler, err := NewBatchScheduler(&lookupTestDecoder{schedulerTestDecoder{slots: 1}}, cfg)
	if err != nil {
		panic(err)
	}
	defer scheduler.Close()
	ctx := context.Background()
	stream, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{0, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, MaxNew: 5})
	if err != nil {
		panic(err)
	}
	for {
		id, err := stream.Next(ctx)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		fmt.Println(id)
	}
	fmt.Println("accepted", stream.SpeculationStats().Accepted)
	// Output:
	// 4
	// 5
	// 6
	// 7
	// 8
	// accepted 3
}

func TestGroupedFixedLookupBudget(t *testing.T) {
	for _, mode := range []NgramMode{NgramSimple, NgramMapK, NgramMapK4V, NgramMod} {
		t.Run(fmt.Sprintf("mode=%d", mode), func(t *testing.T) {
			dec := &groupedLookupTestDecoder{lookupTestDecoder: lookupTestDecoder{schedulerTestDecoder{slots: 2}}}
			b := batchIteration{tokenBudget: 5}
			for _, hits := range []int{1, 2} {
				cfg := NgramLookup{Size: 2, Draft: 4, MinHits: hits, Mode: mode}
				if mode == NgramMod {
					cfg.MinHits = 0
					cfg.MinDraft = 4
				}
				history := []int{0, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4}
				seq := dec.NewSequence().(*schedulerTestSequence)
				seq.pos = len(history) - 1
				b.seqs = append(b.seqs, seq)
				b.tokens = append(b.tokens, 4)
				b.ready = append(b.ready, &scheduledBatchRequest{
					ctx: t.Context(), seq: seq, history: history, pos: seq.pos, promptLen: seq.pos, end: 40,
					lookup: new(promptLookupGate), ngram: cfg,
					stream: &BatchStream{tokens: make(chan BatchToken, servingDraftTokens+1)},
				})
			}
			used, err := b.groupedLookupStep(dec, dec, SpeculativePromptLookup)
			if err != nil || !used || dec.rows != 5 {
				t.Fatalf("used=%t, rows=%d, err=%v", used, dec.rows, err)
			}
			for i, want := range []int{3, 0} {
				stats := b.ready[i].stream.SpeculationStats()
				if stats.Proposed != want || stats.Accepted != want {
					t.Fatalf("row %d: %+v", i, stats)
				}
			}
		})
	}
}

func ExampleNgramMode() {
	// Two earlier copies continue with 5, 6. The newest continues with 9, 8.
	cfg := BatchSchedulerConfig{
		Speculative: SpeculativePromptLookup,
		Ngram:       NgramLookup{Mode: NgramMapK4V, Size: 2, Draft: 2, MinHits: 1},
	}
	scheduler, err := NewBatchScheduler(&lookupTestDecoder{schedulerTestDecoder{slots: 1}}, cfg)
	if err != nil {
		panic(err)
	}
	defer scheduler.Close()
	ctx := context.Background()
	stream, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{0, 3, 4, 5, 6, 0, 3, 4, 5, 6, 0, 3, 4, 9, 8, 0, 3}, MaxNew: 4})
	if err != nil {
		panic(err)
	}
	for {
		id, err := stream.Next(ctx)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		fmt.Println(id)
	}
	fmt.Println("accepted", stream.SpeculationStats().Accepted)
	// Output:
	// 4
	// 5
	// 6
	// 7
	// accepted 2
}

// A file shown with line numbers is copied across its line ends when the
// request offers it without them. The decoder counts up, so the numbers
// 100 and 101 interrupt what the prompt itself can predict.
func TestLookupDraftsFromOfferedText(t *testing.T) {
	prompt := []int{100, 11, 12, 13, 14, 101, 15, 16, 17, 18, 102, 19, 20, 21, 22, 10}
	plain := []int{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22}
	run := func(cfg BatchSchedulerConfig, req BatchRequest) (tokens []int, stats nlp.SpecStats) {
		t.Helper()
		sch, err := NewBatchScheduler(&lookupTestDecoder{schedulerTestDecoder{slots: 1}}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer sch.Close()
		req.Prompt, req.MaxNew = prompt, 12
		stream, err := sch.Submit(t.Context(), req)
		if err != nil {
			t.Fatal(err)
		}
		for {
			token, err := stream.Next(t.Context())
			if errors.Is(err, io.EOF) {
				return tokens, stream.SpeculationStats()
			}
			if err != nil {
				t.Fatal(err)
			}
			tokens = append(tokens, token)
		}
	}
	lookup := BatchSchedulerConfig{Speculative: SpeculativePromptLookup}
	offered := 0
	offer := func() []int { offered++; return plain }
	want, without := run(lookup, BatchRequest{})
	got, with := run(lookup, BatchRequest{LookupText: offer})
	if !slices.Equal(got, want) || len(got) != 12 {
		t.Fatalf("got %v, want %v", got, want)
	}
	if with.Accepted != with.Proposed || with.Accepted < 10 || without.Accepted >= with.Accepted {
		t.Fatalf("with the text %+v, without %+v", with, without)
	}
	if offered != 1 {
		t.Fatalf("asked for the text %d times", offered)
	}
	// Requests that cannot use the text do not pay for it.
	fixed := lookup
	fixed.Ngram = NgramLookup{Size: 2, Draft: 4, MinHits: 1}
	run(fixed, BatchRequest{LookupText: offer})
	run(lookup, BatchRequest{LookupText: offer, DisableSpeculation: true})
	run(BatchSchedulerConfig{}, BatchRequest{LookupText: offer})
	if offered != 1 {
		t.Fatalf("asked for unused text %d times", offered-1)
	}
}

// Where a line matches in the prompt and in the offered text alike, the
// offered text continues past its end.
func TestLookupPrefersOfferedText(t *testing.T) {
	line := []int{11, 12, 13, 14, 15, 16, 17, 18, 19}
	history := append(slices.Concat([]int{100}, line, []int{101}, []int{21, 22, 23}), line...)
	plain := slices.Concat(line, []int{21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36})
	r := &scheduledBatchRequest{history: history, promptLen: 14, lookupText: plain, lookup: new(promptLookupGate)}
	if got := r.lookupDraft(40, false); !slices.Equal(got, plain[9:]) {
		t.Fatalf("drafted %v, want %v", got, plain[9:])
	}
	// A longer match in the prompt means that the output repeats its numbers.
	r.history = append(slices.Clone(history[:10]), 101, 21, 22, 23, 100, 11, 12)
	if got := r.lookupDraft(3, false); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatalf("drafted %v", got)
	}
	r.lookupText = []int{12, 99, 98, 97}
	if got := r.lookupDraft(3, false); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatalf("a shorter match in the text won: %v", got)
	}
}
