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

type draftTestSequence struct {
	owner  *draftTestDecoder
	tokens []int32
}

func (s *draftTestSequence) Len() int { return len(s.tokens) }
func (s *draftTestSequence) Release() { s.owner.active-- }

// draftTestDecoder predicts token+1 like the target, except after
// multiples of wrongEvery, where it guesses token+2.
type draftTestDecoder struct {
	slots, active, wrongEvery int
	decodes, truncations      int
	closed                    bool
	t                         *testing.T
}

func (d *draftTestDecoder) Ctx() int { return 64 }
func (d *draftTestDecoder) NewSequence() gpudecode.BatchSequence {
	if d.active == d.slots {
		return nil
	}
	d.active++
	return &draftTestSequence{owner: d}
}
func (d *draftTestDecoder) guess(token int32) int32 {
	if d.wrongEvery > 0 && token%int32(d.wrongEvery) == 0 {
		return token + 2
	}
	return token + 1
}
func (d *draftTestDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	d.decodes++
	s := active[0].(*draftTestSequence)
	s.tokens = append(s.tokens, tokens[0])
	return []int32{d.guess(tokens[0])}, nil
}
func (d *draftTestDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	s := active[0].(*draftTestSequence)
	s.tokens = append(s.tokens, prompts[0]...)
	return []int32{d.guess(prompts[0][len(prompts[0])-1])}, nil
}
func (d *draftTestDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	return nil, errors.New("greedy only")
}
func (d *draftTestDecoder) Close()            { d.closed = true }
func (d *draftTestDecoder) canTruncate() bool { return true }
func (d *draftTestDecoder) truncateSequence(seq gpudecode.BatchSequence, n int) error {
	s := seq.(*draftTestSequence)
	if n > len(s.tokens) {
		return fmt.Errorf("truncate %d tokens to %d", len(s.tokens), n)
	}
	s.tokens = s.tokens[:n]
	d.truncations++
	// The kept tokens are the history the target accepted: 1, 2, 3, ...
	for i, token := range s.tokens {
		if token != int32(i+1) {
			d.t.Errorf("draft sequence %v is not the accepted history", s.tokens)
			break
		}
	}
	return nil
}

func TestBatchSchedulerDraftModel(t *testing.T) {
	collect := func(sch *BatchScheduler, req BatchRequest) ([]int, nlp.SpecStats) {
		t.Helper()
		ctx := context.Background()
		stream, err := sch.Submit(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		var got []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				return got, stream.SpeculationStats()
			}
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, token)
		}
	}
	want := make([]int, 20)
	for i := range want {
		want[i] = 4 + i
	}
	for _, tc := range []struct {
		wrongEvery, max, min int
		disable              bool
	}{
		{0, 0, 0, false}, // a perfect draft, 3 tokens per step
		{5, 4, 0, false}, // some rejections
		{2, 6, 0, false}, // mostly rejected
		{5, 4, 4, false}, // short drafts are dropped
		{0, 0, 0, true},  // opted out
	} {
		draft := &draftTestDecoder{slots: 1, wrongEvery: tc.wrongEvery, t: t}
		target := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
		sch, err := NewBatchScheduler(target, BatchSchedulerConfig{Speculative: SpeculativeDraft,
			Draft: &DraftModel{Decoder: draft, Max: tc.max, Min: tc.min}})
		if err != nil {
			t.Fatal(err)
		}
		got, stats := collect(sch, BatchRequest{Prompt: []int{1, 2, 3}, MaxNew: 20, DisableSpeculation: tc.disable})
		sch.Close()
		if !slices.Equal(got, want) {
			t.Fatalf("%+v: got %v, want %v", tc, got, want)
		}
		t.Logf("%+v: %+v, %d draft decodes, %d truncations", tc, stats, draft.decodes, draft.truncations)
		switch {
		case tc.disable:
			if stats.Proposed != 0 || draft.decodes != 0 {
				t.Errorf("an opted-out request drafted: %+v", stats)
			}
		case tc.wrongEvery == 0:
			// Every step proposes 3 and accepts them all, plus the target's own token.
			if stats.Proposed != stats.Accepted || stats.Accepted < 12 {
				t.Errorf("perfect draft: %+v", stats)
			}
		case tc.min > 0:
			if stats.Proposed%tc.min != 0 {
				t.Errorf("a draft shorter than %d was verified: %+v", tc.min, stats)
			}
		default:
			if stats.Accepted == 0 || stats.Accepted >= stats.Proposed || draft.truncations == 0 {
				t.Errorf("rejections: %+v, %d truncations", stats, draft.truncations)
			}
		}
		if draft.active != 0 || !draft.closed {
			t.Errorf("draft sequences left open (%d) or decoder not closed (%v)", draft.active, draft.closed)
		}
	}

	target := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
	for _, bad := range []*DraftModel{nil, {}, {Decoder: &draftTestDecoder{}, Max: 25}, {Decoder: &draftTestDecoder{}, MinProbability: 2}} {
		if _, err := NewBatchScheduler(target, BatchSchedulerConfig{Speculative: SpeculativeDraft, Draft: bad}); err == nil {
			t.Errorf("accepted draft %+v", bad)
		}
	}
	if _, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{Speculative: SpeculativeDraft,
		Draft: &DraftModel{Decoder: &draftTestDecoder{}}}); err == nil {
		t.Error("accepted a target that cannot verify drafts")
	}
}

func TestTopKShare(t *testing.T) {
	logits := make([]float32, 20)
	logits[7], logits[3] = 2, 2 // a tie keeps the lower index
	next, p := topKShare(logits, 10)
	if next != 3 {
		t.Fatalf("argmax %d", next)
	}
	// Two logits of 2 and eight of 0 among the top 10.
	want := 1 / (2 + 8/float32(7.389056))
	if d := p - want; d > 1e-5 || d < -1e-5 {
		t.Fatalf("share %v, want %v", p, want)
	}
}

func TestDraftStopsAtTargetVocabulary(t *testing.T) {
	draft := &draftTestDecoder{slots: 1, t: t}
	r := &scheduledBatchRequest{history: []int{1, 2, 3}, pos: 2}
	var b batchIteration
	n, err := b.draftTokens(r, &DraftModel{Decoder: draft}, 3, 5)
	if err != nil {
		t.Fatal(err)
	}
	defer r.draftSeq.Release()
	if n != 1 || !slices.Equal(b.draftWindow[:n+1], []int{3, 4}) || r.draftLen != 4 {
		t.Fatalf("window %v, draft position %d", b.draftWindow[:n+1], r.draftLen)
	}
}
