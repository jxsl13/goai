package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type shiftTestSequence struct {
	owner  *shiftTestDecoder
	tokens []int32
}

func (s *shiftTestSequence) Len() int { return len(s.tokens) }
func (s *shiftTestSequence) Release() {
	s.owner.active--
	s.owner.seen = append(s.owner.seen, s.tokens)
}

// shiftTestDecoder predicts token+1 and records each sequence's contents.
type shiftTestDecoder struct {
	ctx, slots, active int
	seen               [][]int32
}

func (d *shiftTestDecoder) Ctx() int { return d.ctx }
func (d *shiftTestDecoder) NewSequence() gpudecode.BatchSequence {
	if d.active == d.slots {
		return nil
	}
	d.active++
	return &shiftTestSequence{owner: d}
}
func (d *shiftTestDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	out := make([]int32, len(tokens))
	for i, token := range tokens {
		s := active[i].(*shiftTestSequence)
		if len(s.tokens) == d.ctx {
			return nil, errors.New("decode past the context")
		}
		s.tokens = append(s.tokens, token)
		out[i] = token + 1
	}
	return out, nil
}
func (d *shiftTestDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	return nil, errors.New("greedy only")
}
func (d *shiftTestDecoder) Close() {}

func TestBatchSchedulerContextShift(t *testing.T) {
	run := func(dec *shiftTestDecoder, req BatchRequest) ([]int, int, error) {
		sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{})
		if err != nil {
			t.Fatal(err)
		}
		defer sch.Close()
		ctx := context.Background()
		stream, err := sch.Submit(ctx, req)
		if err != nil {
			return nil, 0, err
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				return out, stream.ContextShifts(), nil
			}
			if err != nil {
				return out, stream.ContextShifts(), err
			}
			out = append(out, token)
		}
	}
	// Without a shift the request ends at the context.
	got, _, err := run(&shiftTestDecoder{ctx: 16, slots: 1}, BatchRequest{Prompt: []int{1, 2, 3}, MaxNew: 40})
	if err != nil || len(got) != 13 {
		t.Fatalf("unshifted: %d tokens, %v", len(got), err)
	}
	for _, tc := range []struct{ keep, discard, shifts int }{
		{1, 0, 4}, // llama-server's default: keep BOS, drop half
		{3, 0, 5}, // keep the prompt
		{2, 4, 7}, // a fixed discard: 13 tokens, then one shift per 4
	} {
		dec := &shiftTestDecoder{ctx: 16, slots: 1}
		got, shifts, err := run(dec, BatchRequest{Prompt: []int{1, 2, 3}, MaxNew: 40, ContextShift: &ContextShift{Keep: tc.keep, Discard: tc.discard}})
		if err != nil {
			t.Fatalf("%+v: %v", tc, err)
		}
		want := make([]int, 40)
		for i := range want {
			want[i] = 4 + i
		}
		if !slices.Equal(got, want) || shifts != tc.shifts {
			t.Fatalf("%+v: %d shifts, got %v", tc, shifts, got)
		}
		// Every sequence held the kept start and then one contiguous run.
		for _, seq := range dec.seen {
			if len(seq) > dec.ctx {
				t.Fatalf("%+v: sequence of %d tokens", tc, len(seq))
			}
			for i := range min(tc.keep, len(seq)) {
				if seq[i] != int32(i+1) {
					t.Fatalf("%+v: kept tokens %v", tc, seq)
				}
			}
			for i := tc.keep + 1; i < len(seq); i++ {
				if seq[i] != seq[i-1]+1 {
					t.Fatalf("%+v: sequence %v is not the kept start and one run", tc, seq)
				}
			}
		}
		if len(dec.seen) != tc.shifts+1 || dec.active != 0 {
			t.Fatalf("%+v: %d sequences, %d still active", tc, len(dec.seen), dec.active)
		}
	}
	if _, _, err := run(&shiftTestDecoder{ctx: 16, slots: 1}, BatchRequest{Prompt: []int{1}, MaxNew: 4, ContextShift: &ContextShift{Keep: -1}}); err == nil {
		t.Fatal("accepted a negative keep")
	}
	// Keep is capped at the context minus 4, as in llama-server, so a shift
	// always drops at least one token.
	got, shifts, err := run(&shiftTestDecoder{ctx: 16, slots: 1}, BatchRequest{Prompt: []int{1, 2, 3}, MaxNew: 40, ContextShift: &ContextShift{Keep: 15}})
	if err != nil || len(got) != 40 || shifts != 27 {
		t.Fatalf("keep 15: %d tokens, %d shifts, %v", len(got), shifts, err)
	}
}

type shiftLookupDecoder struct{ lookupTestDecoder }

func (*shiftLookupDecoder) Ctx() int { return 16 }

func (d *shiftLookupDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) ([]int, error) {
	if seq.Len()+len(window) > d.Ctx() {
		return nil, errors.New("speculative verification crossed the context boundary")
	}
	return d.lookupTestDecoder.verifyLookup(seq, window)
}

type shiftDraftDecoder struct {
	draftTestDecoder
	opened int
}

func (d *shiftDraftDecoder) NewSequence() gpudecode.BatchSequence {
	d.opened++
	return d.draftTestDecoder.NewSequence()
}

func TestContextShiftSpeculation(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mode  SpeculativeMode
		ngram NgramLookup
	}{
		{"prompt-lookup", SpeculativePromptLookup, NgramLookup{}},
		{"ngram-map-k", SpeculativePromptLookup, NgramLookup{Size: 2, Draft: 2, MinHits: 1, Mode: NgramMapK}},
		{"ngram-map-k4v", SpeculativePromptLookup, NgramLookup{Size: 2, Draft: 2, MinHits: 1, Mode: NgramMapK4V}},
		{"ngram-mod", SpeculativePromptLookup, NgramLookup{Mode: NgramMod, Size: 2, Draft: 3, MinDraft: 1}},
		{"draft", SpeculativeDraft, NgramLookup{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mode := tc.mode
			target := &shiftLookupDecoder{lookupTestDecoder{schedulerTestDecoder{slots: 1}}}
			draft := &shiftDraftDecoder{draftTestDecoder: draftTestDecoder{slots: 1, t: t}}
			cfg := BatchSchedulerConfig{Speculative: mode, Ngram: tc.ngram}
			if mode == SpeculativeDraft {
				cfg.Draft = &DraftModel{Decoder: draft, Max: 6}
			}
			s, err := NewBatchScheduler(target, cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			ctx := context.Background()
			prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5}
			stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 31, ContextShift: &ContextShift{Keep: 1}})
			if err != nil {
				t.Fatal(err)
			}
			for i := range 31 {
				token, err := stream.Next(ctx)
				if err != nil || token != 6+i {
					t.Fatalf("step %d: token %d, error %v", i, token, err)
				}
			}
			if _, err := stream.Next(ctx); err != io.EOF {
				t.Fatalf("end: %v", err)
			}
			if stream.ContextShifts() != 4 || stream.SpeculationStats().Proposed == 0 {
				t.Fatalf("shifts %d, stats %+v", stream.ContextShifts(), stream.SpeculationStats())
			}
			if mode == SpeculativeDraft && (draft.opened != 5 || draft.active != 0) {
				t.Fatalf("draft sequences opened %d, active %d", draft.opened, draft.active)
			}
		})
	}
}
