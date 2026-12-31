package gpu

import (
	"context"
	"errors"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

type cachePolicyDecoder struct {
	read, saved int
}

type cachePolicySequence struct {
	decoder *cachePolicyDecoder
	pos     int
}

func (d *cachePolicyDecoder) Ctx() int { return 64 }
func (d *cachePolicyDecoder) Close()   {}
func (d *cachePolicyDecoder) NewSequence() gpudecode.BatchSequence {
	return &cachePolicySequence{decoder: d}
}

func (d *cachePolicyDecoder) NewSequenceForPrompt(tokens []int) gpudecode.BatchSequence {
	d.read++
	return &cachePolicySequence{decoder: d, pos: len(tokens) - 1}
}

func (*cachePolicyDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	out := make([]int32, len(tokens))
	for i, seq := range active {
		seq.(*cachePolicySequence).pos++
		out[i] = tokens[i] + 1
	}
	return out, nil
}

func (*cachePolicyDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	return nil, errors.New("cache test expects greedy decoding")
}

func (s *cachePolicySequence) Len() int               { return s.pos }
func (*cachePolicySequence) Release()                 {}
func (s *cachePolicySequence) RememberPrompt([]int)   { s.decoder.saved++ }
func (s *cachePolicySequence) RememberConsumed([]int) { s.decoder.saved++ }

func TestBatchRequestCachePromptOverridesScheduler(t *testing.T) {
	for _, spec := range []struct {
		name     string
		reuse    bool
		override *bool
		want     bool
	}{{"warm default", true, nil, true}, {"cold override", true, new(false), false},
		{"cold default", false, nil, false}, {"warm override", false, new(true), true}} {
		t.Run(spec.name, func(t *testing.T) {
			d := new(cachePolicyDecoder)
			s, err := NewBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: spec.reuse})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			stream, err := s.Submit(context.Background(), BatchRequest{
				Prompt: []int{1, 2, 3}, MaxNew: 1, CachePrompt: spec.override,
			})
			if err != nil {
				t.Fatal(err)
			}
			if token, err := stream.Next(context.Background()); err != nil || token != 4 {
				t.Fatalf("generated token=%d err=%v", token, err)
			}
			if _, err := stream.Next(context.Background()); !errors.Is(err, io.EOF) {
				t.Fatalf("completion ended with %v", err)
			}
			want := 0
			if spec.want {
				want = 2
			}
			if stream.CachedPromptTokens() != want || d.saved != want || (d.read != 0) != spec.want {
				t.Fatalf("cache reads %d, saved states %d, cached tokens %d", d.read, d.saved, stream.CachedPromptTokens())
			}
		})
	}
}

type cachePolicyForks struct {
	count int
	tails bool
}

func (*cachePolicyForks) promptLoRADefaults() []float32  { return nil }
func (d *cachePolicyForks) canForkPromptTail() bool      { return d.tails }
func (*cachePolicyForks) promptForkNeedsLiveState() bool { return false }
func (d *cachePolicyForks) forkPromptPrefixes(forks []promptPrefixFork) error {
	d.count += len(forks)
	return nil
}

func TestColdRequestsNeitherGiveNorReceiveConcurrentPrefixes(t *testing.T) {
	history := make([]int, 40)
	for i := range history {
		history[i] = i
	}
	for _, spec := range []struct {
		name           string
		source, target bool
		copies         int
	}{{"cold source", false, true, 0}, {"cold target", true, false, 0}, {"both warm", true, true, 1}} {
		t.Run(spec.name, func(t *testing.T) {
			d := new(cachePolicyForks)
			b := new(batchIteration)
			source := &scheduledBatchRequest{history: history, pos: 32, reusePrompt: spec.source, stream: new(BatchStream)}
			target := &scheduledBatchRequest{history: history, reusePrompt: spec.target, stream: new(BatchStream)}
			if err := b.sharePromptPrefixes(d, []*scheduledBatchRequest{source, target}); err != nil {
				t.Fatal(err)
			}
			if b.sharedPage != (spec.copies > 0) {
				t.Fatalf("shared page = %t with %d copies", b.sharedPage, spec.copies)
			}
			if d.count != spec.copies || target.pos != 32*spec.copies {
				t.Fatalf("copied %d prefixes, target position is %d", d.count, target.pos)
			}
		})
	}
}

func TestConcurrentPromptTailPolicy(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*scheduledBatchRequest, *scheduledBatchRequest)
		want   int
	}{
		{"matching", nil, 14},
		{"different sampling row", func(_, r *scheduledBatchRequest) { r.history[14]++ }, 14},
		{"different tail", func(_, r *scheduledBatchRequest) { r.history[13]++ }, 0},
		{"uncached source", func(r, _ *scheduledBatchRequest) { r.reusePrompt = false }, 0},
		{"uncached target", func(_, r *scheduledBatchRequest) { r.reusePrompt = false }, 0},
		{"different adapter", func(_, r *scheduledBatchRequest) { r.lora = []float32{1} }, 0},
		{"mtp", func(r, _ *scheduledBatchRequest) { r.mtp = true }, 0},
		{"unfinished longer source", func(r, _ *scheduledBatchRequest) { r.history = append(r.history, 1); r.pos = 5 }, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := &scheduledBatchRequest{history: make([]int, 15), pos: 14, reusePrompt: true, stream: new(BatchStream)}
			target := &scheduledBatchRequest{history: make([]int, 15), reusePrompt: true, stream: new(BatchStream)}
			if tc.change != nil {
				tc.change(source, target)
			}
			var step batchIteration
			dec := &cachePolicyForks{tails: true}
			if err := step.sharePromptPrefixes(dec, []*scheduledBatchRequest{source, target}); err != nil {
				t.Fatal(err)
			}
			if target.pos != tc.want || target.stream.CachedPromptTokens() != tc.want || len(step.prefillWait) > 0 && step.prefillWait[1] {
				t.Fatalf("reused %d rows, want %d, waits %v", target.pos, tc.want, step.prefillWait)
			}
		})
	}
}

func TestHardLogitBiasMasksScoresAndGreedyTokens(t *testing.T) {
	bias := map[int]float32{0: float32(math.Inf(-1))}
	if err := validateBatchLogitBias(bias); err != nil {
		t.Fatal(err)
	}
	for _, value := range []float32{float32(math.Inf(1)), float32(math.NaN()), -101, 101} {
		if err := validateBatchLogitBias(map[int]float32{0: value}); err == nil {
			t.Fatalf("accepted invalid bias %g", value)
		}
	}
	logits := []float32{31, 4, 2}
	if got := sampleBatchRow(nil, logits, make([]float64, len(logits)), nil, bias); got != 1 {
		t.Fatalf("sampled masked token: got %d, want 1", got)
	}
	b := batchIteration{
		masks:        [][]uint32{{7}},
		samplingRows: []batchSamplingRow{{bias: bias}},
	}
	b.packMasks(len(logits))
	if got := b.maskWords[0]; got != 6 || b.masks[0][0] != 7 {
		t.Fatalf("mask = %b, guide mask = %b", got, b.masks[0][0])
	}
	for _, s := range batchHostLogprobs(logits, nil, bias, 1, 2) {
		if s.ID == 0 {
			t.Fatal("returned a score for a masked token")
		}
	}
}

func TestConcurrentPrefixAdapterGroups(t *testing.T) {
	for _, pos := range []int{0, 32} {
		// Interleave otherwise identical requests so matching scales must
		// still find each other across a different adapter and the base.
		mixes := [][]float32{{1, 0}, {0, 1}, {0, 0}, {1, 0}, {.5, 0}, {0, 1}}
		running := make([]*scheduledBatchRequest, len(mixes))
		for i, mix := range mixes {
			running[i] = &scheduledBatchRequest{lora: mix, reusePrompt: true, history: make([]int, 40), stream: new(BatchStream)}
		}
		running[0].pos, running[1].pos = pos, pos
		var b batchIteration
		d := new(cachePolicyForks)
		if err := b.sharePromptPrefixes(d, running); err != nil {
			t.Fatal(err)
		}
		for i, r := range running {
			follower := i == 3 || i == 5
			want := 0
			if follower {
				want = pos
			}
			if b.prefillWait[i] != (pos == 0 && follower) || r.stream.CachedPromptTokens() != want {
				t.Errorf("position %d row %d: waiting %t cached %d", pos, i, b.prefillWait[i], r.stream.CachedPromptTokens())
			}
		}
	}
}

func BenchmarkConcurrentPrefixAdapterGroups(b *testing.B) {
	const rows = 64
	history := make([]int, 4097)
	running := make([]*scheduledBatchRequest, rows)
	for i := range running {
		mix := make([]float32, 8)
		mix[i%len(mix)] = 1
		running[i] = &scheduledBatchRequest{lora: mix, reusePrompt: true, history: slices.Clone(history), stream: new(BatchStream)}
	}
	var step batchIteration
	var dec cachePolicyForks
	b.ReportAllocs()
	for b.Loop() {
		for i, r := range running {
			r.pos = 0
			if i < 8 {
				r.pos = 4096
			}
		}
		if err := step.sharePromptPrefixes(&dec, running); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(dec.count)/float64(b.N), "forks/op")
}

func TestSharedPromptTokens(t *testing.T) {
	a := make([]int, 3*sharedPromptBlock+7)
	for i := range a {
		a[i] = i + 1
	}
	b := slices.Clone(a)
	for i := range a {
		want := i - i%sharedPromptBlock
		if got := sharedPromptTokens(a, b[:i]); got != want {
			t.Fatalf("length %d: got %d want %d", i, got, want)
		}
		b[i]++
		if got := sharedPromptTokens(b, a); got != want {
			t.Fatalf("difference at %d: got %d want %d", i, got, want)
		}
		b[i]--
	}
}

func TestQueuedPrefixEligibility(t *testing.T) {
	request := func() *scheduledBatchRequest {
		return &scheduledBatchRequest{history: make([]int, 97), promptLen: 97, reusePrompt: true}
	}
	for _, tc := range []struct {
		name   string
		change func(*scheduledBatchRequest)
	}{
		{"cold", func(r *scheduledBatchRequest) { r.reusePrompt = false }},
		{"different adapter", func(r *scheduledBatchRequest) { r.lora = []float32{1} }},
		{"draft state", func(r *scheduledBatchRequest) { r.mtp = true }},
		{"preempted", func(r *scheduledBatchRequest) { r.preempted = true }},
		{"complete hit", func(r *scheduledBatchRequest) { r.history[80] = 0 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			leader, next := request(), request()
			next.history[80] = 1
			tc.change(next)
			s := BatchScheduler{waiting: []*scheduledBatchRequest{next}}
			s.planQueuedPrefix([]*scheduledBatchRequest{leader})
			if leader.queuedPrefix > 0 {
				t.Fatalf("unexpected split at %d", leader.queuedPrefix)
			}
		})
	}
	leader, next := request(), request()
	s := BatchScheduler{}
	s.planQueuedPrefix([]*scheduledBatchRequest{leader})
	leader.pos = 32
	next.history[80] = 1
	s.waiting = append(s.waiting, next)
	s.planQueuedPrefix([]*scheduledBatchRequest{leader})
	if leader.queuedPrefix != 80 {
		t.Fatalf("late arrival should split at 80, got %d", leader.queuedPrefix)
	}
}

func TestQueuedPrefixChoosesLongestEligibleLeader(t *testing.T) {
	request := func(n int) *scheduledBatchRequest {
		r := &scheduledBatchRequest{history: make([]int, 129), promptLen: 129, reusePrompt: true}
		r.history[n] = 1
		return r
	}
	next := request(128)
	short, long, tie, decoding, other := request(64), request(96), request(96), request(112), request(120)
	decoding.pos = 128
	other.lora = []float32{1}
	s := BatchScheduler{waiting: []*scheduledBatchRequest{next}}
	running := []*scheduledBatchRequest{decoding, short, long, tie, other}
	s.planQueuedPrefix(running)
	if long.queuedPrefix != 96 {
		t.Fatalf("queued boundary = %d, want 96", long.queuedPrefix)
	}
	for _, r := range []*scheduledBatchRequest{short, tie, decoding, other} {
		if r.queuedPrefix > 0 {
			t.Fatalf("extra split at %d", r.queuedPrefix)
		}
	}
}

func TestMetalSlotPromptSimilarity(t *testing.T) {
	prompt := []int{1, 2, 3, 4}
	for _, tc := range []struct {
		name                 string
		threshold            float32
		wantSlot, wantLength int
	}{
		{"disabled", 0, 0, 1},
		{"above", .49, 1, 2},
		{"equal", .5, 0, 1},
		{"below", .9, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := batchedMetalDecoder{
				model: &Decoder{}, slotSimilarity: &tc.threshold,
				slots: []*metalBatchSequence{nil, nil, {}, nil},
				prefixes: []metalSlotPrefix{
					{live: []int{1, 9}, used: 1},
					{live: []int{1, 2, 9}, used: 2},
					{live: prompt},
					{live: prompt, lora: "other", used: 3},
				},
			}
			seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
			if seq.slot != tc.wantSlot || seq.length != tc.wantLength {
				t.Fatalf("slot %d reused %d, want slot %d reusing %d", seq.slot, seq.length, tc.wantSlot, tc.wantLength)
			}
		})
	}
	// A full match qualifies before the last token is set aside for logits.
	threshold := float32(.9)
	b := batchedMetalDecoder{model: &Decoder{}, slotSimilarity: &threshold, slots: make([]*metalBatchSequence, 2),
		prefixes: []metalSlotPrefix{{}, {live: prompt, used: 1}}}
	if seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence); seq.slot != 1 || seq.length != 3 {
		t.Fatalf("exact match: slot %d length %d", seq.slot, seq.length)
	}
}

func TestMetalIdleSlotRecency(t *testing.T) {
	b := batchedMetalDecoder{model: &Decoder{}, slots: make([]*metalBatchSequence, 2), slotSimilarity: new(float32)}
	first := b.NewSequenceForPrompt([]int{1}).(*metalBatchSequence)
	second := b.NewSequenceForPrompt([]int{2}).(*metalBatchSequence)
	// The second request finishes first. Its slot should be the first
	// reused for an unrelated prompt, even though it started later.
	second.length = 1
	second.RememberConsumed([]int{2})
	second.Release()
	first.length = 1
	first.RememberConsumed([]int{1})
	first.Release()
	next := b.NewSequenceForPrompt([]int{3}).(*metalBatchSequence)
	if next.slot != second.slot {
		t.Fatalf("reused slot %d, want least recently completed slot %d", next.slot, second.slot)
	}
}

func TestQueuedPrefixHeadChanges(t *testing.T) {
	request := func(n int) *scheduledBatchRequest {
		r := &scheduledBatchRequest{ctx: t.Context(), history: make([]int, 161), promptLen: 161, reusePrompt: true}
		r.history[n] = 1
		return r
	}
	for _, previous := range []int{0, 96} {
		leader := request(160)
		running := []*scheduledBatchRequest{leader}
		head := request(previous)
		ctx, cancel := context.WithCancel(t.Context())
		head.ctx = ctx
		head.stopWake = context.AfterFunc(ctx, func() {})
		head.stream = &BatchStream{tokens: make(chan BatchToken)}
		s := BatchScheduler{waiting: []*scheduledBatchRequest{head, request(128)}}
		s.planQueuedPrefix(running)
		cancel()
		if leader.queuedPrefix != previous {
			t.Fatalf("first split = %d, want %d", leader.queuedPrefix, previous)
		}
		leader.pos = 32
		s.requestCanceled()
		running = s.admit(&batchIteration{pressureAt: 1}, running)
		if !errors.Is(head.stream.err, context.Canceled) {
			t.Fatalf("queue head finished with %v", head.stream.err)
		}
		s.planQueuedPrefix(running)
		if leader.queuedPrefix != 128 {
			t.Fatalf("after replacing %d-token match: split = %d, want 128", previous, leader.queuedPrefix)
		}
		leader.pos = 120
		s.planQueuedPrefix(running)
		if leader.queuedPrefix != 128 {
			t.Fatal("unchanged head lost the imminent split")
		}
		if previous == 0 {
			s.waiting = nil
		} else {
			// A previously admitted head can return after preemption.
			head.preempted = true
			s.waiting[0] = head
		}
		s.planQueuedPrefix(running)
		if leader.queuedPrefix != 0 {
			t.Fatal("obsolete split survived a queue change")
		}
	}
}

func TestMetalResidentReplayEligibility(t *testing.T) {
	history := []int{1, 2, 3}
	row := &gptStorageBuffer{n: 64}
	d := &batchedMetalDecoder{model: &Decoder{v: 64, logits: new(bufSlot)}, slots: make([]*metalBatchSequence, 2), prefixes: make([]metalSlotPrefix, 2), lora: &metalLoRA{defaults: []float32{1}}}
	d.model.logits.b = row
	last := metalReplayRow{slot: 1, buf: row}
	d.prefixes[1] = metalSlotPrefix{live: history, lora: d.loraKeyFor(nil)}
	for _, change := range []func(*scheduledBatchRequest){
		func(r *scheduledBatchRequest) { r.history = []int{1, 2, 4} },
		func(r *scheduledBatchRequest) { r.lora = []float32{0} },
		func(r *scheduledBatchRequest) { r.preempted = true },
		func(r *scheduledBatchRequest) { r.reusePrompt = false },
		func(r *scheduledBatchRequest) { r.drafts = true },
		func(r *scheduledBatchRequest) { r.mtp = true },
		func(r *scheduledBatchRequest) { r.deferredTokens = 1 },
	} {
		r := &scheduledBatchRequest{history: history, reusePrompt: true}
		change(r)
		if d.reserveReplay(r, last) != nil || r.resident != nil {
			t.Fatalf("unexpected replay for %+v", r)
		}
	}
	r := &scheduledBatchRequest{history: history, reusePrompt: true, lora: []float32{1}}
	d.model.logits.b = &gptStorageBuffer{n: 64}
	if d.reserveReplay(r, last) != nil {
		t.Fatal("replayed replaced buffer")
	}
	d.model.logits.b = row
	d.slotSimilarity = new(float32(0))
	if d.reserveReplay(r, last) != nil {
		t.Fatal("overrode recency-only selection")
	}
	d.slotSimilarity = new(float32(.1))
	seq := d.reserveReplay(r, last)
	if seq == nil || seq.slot != 1 || seq.length != 3 || r.resident == nil || r.resident.buf != row {
		t.Fatal("matching adapter did not reuse resident row")
	}
	// Abandoning the reservation without a successful generation must
	// prevent a subsequent cache hit.
	seq.Release()
	if d.reserveReplay(&scheduledBatchRequest{history: history, reusePrompt: true}, last) != nil {
		t.Fatal("replayed unpublished history")
	}
}

func TestConcurrentMTPWaitsForCommittedBatch(t *testing.T) {
	// The leader starts at an unaligned cache hit. Its ordinary next group
	// ends at 201. The prompts diverge inside the following 96-row group.
	const width = 96
	source := &scheduledBatchRequest{mtp: true, reusePrompt: true, history: make([]int, 304), promptLen: 304, pos: 105, stream: new(BatchStream)}
	target := &scheduledBatchRequest{mtp: true, reusePrompt: true, history: make([]int, 303), promptLen: 303, stream: new(BatchStream)}
	target.history[258] = 1
	plain := &scheduledBatchRequest{reusePrompt: true, history: make([]int, 304), promptLen: 304, pos: 256, stream: new(BatchStream)}
	running := []*scheduledBatchRequest{source, plain, target}
	step := batchIteration{mtpForkRows: width}
	dec := new(cachePolicyForks)
	if err := step.sharePromptPrefixes(dec, running); err != nil {
		t.Fatal(err)
	}
	if !step.prefillWait[2] || step.prefillEnd[0] != 0 || dec.count != 0 {
		t.Fatalf("early copy or split: waits %v, stops %v, forks %d", step.prefillWait, step.prefillEnd, dec.count)
	}
	source.pos += width
	if err := step.sharePromptPrefixes(dec, running); err != nil {
		t.Fatal(err)
	}
	if target.pos != source.pos || dec.count != 1 || target.stream.CachedPromptTokens() != source.pos || step.prefillWait[2] {
		t.Fatalf("forked %d tokens from position %d, forks %d", target.pos, source.pos, dec.count)
	}
}

// Only a divergent first page uses the row cap. Complete matches and
// complete pages retain their full length.
func TestFirstPagePromptFork(t *testing.T) {
	for _, tc := range []struct {
		name                                      string
		minimum, limit, common, left, right, stop int
	}{
		{"below", 8, 31, 7, 3, 4, 0},
		{"minimum", 8, 31, 8, 3, 4, 8},
		{"equal", 8, 31, 16, 4, 4, 16},
		{"partial", 8, 31, 31, 6, 3, 31},
		{"below-wide", 17, 17, 16, 3, 6, 0},
		{"wide", 17, 17, 17, 3, 6, 17},
		{"capped", 17, 17, 27, 3, 6, 17},
		{"equal-capped", 17, 17, 31, 4, 4, 17},
		{"complete", 17, 17, 27, 1, 1, 27},
		{"full-page", 17, 17, 32, 4, 3, 32},
		{"short-tail", 8, 31, 39, 3, 6, 32},
		{"next-page", 17, 17, 40, 4, 3, 40},
		{"second-page", 8, 31, 63, 3, 6, 63},
		{"third-page", 8, 31, 88, 3, 6, 88},
		{"later-end", 8, 31, 48, 1, 4, 32},
		{"later-disabled", 0, 0, 48, 3, 6, 32},
		{"later-tail", 17, 17, 40, 4, 4, 40},
		{"ends-at-branch", 17, 17, 27, 5, 1, 0},
		{"disabled", 0, 0, 12, 3, 3, 0},
		{"no-reuse", 8, 31, 12, 3, 4, 0},
		{"adapter", 8, 31, 12, 3, 4, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dec := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{}, minSharedRows: tc.minimum, firstPageRows: tc.limit}
			a := &scheduledBatchRequest{history: make([]int, tc.common+tc.left), reusePrompt: true}
			b := &scheduledBatchRequest{history: make([]int, tc.common+tc.right), reusePrompt: tc.name != "no-reuse"}
			b.history[tc.common] = 1
			if tc.name == "adapter" {
				b.lora = []float32{1}
			}
			var step batchIteration
			if err := step.sharePromptPrefixes(dec, []*scheduledBatchRequest{a, b}); err != nil {
				t.Fatal(err)
			}
			if tc.stop == 0 && len(step.prefillWait) == 0 {
				return
			}
			if step.prefillEnd[0] != tc.stop || step.prefillWait[1] != (tc.stop > 0) || step.prefillWait[0] || step.prefillEnd[1] != 0 {
				t.Fatalf("stops %v waits %v, want leader stop %d", step.prefillEnd, step.prefillWait, tc.stop)
			}
		})
	}
}

func TestFirstPagePromptForkWithoutSparePage(t *testing.T) {
	dec := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{pages: [][]uint32{{0}, nil}}, minSharedRows: 8, firstPageRows: 31}
	src := &metalBatchSequence{decoder: dec, slot: 0, length: 16}
	dst := &metalBatchSequence{decoder: dec, slot: 1}
	dec.slots = []*metalBatchSequence{src, dst}
	a := &scheduledBatchRequest{history: make([]int, 20), pos: 16, reusePrompt: true, seq: src}
	b := &scheduledBatchRequest{history: make([]int, 20), reusePrompt: true, seq: dst, stream: new(BatchStream)}
	b.history[16] = 1
	var step batchIteration
	if err := step.sharePromptPrefixes(dec, []*scheduledBatchRequest{a, b}); err != nil {
		t.Fatal(err)
	}
	if step.prefillWait[1] || b.pos != 0 || dst.Len() != 0 || step.metrics.PrefixCacheHits != 0 || b.stream.CachedPromptTokens() != 0 {
		t.Fatal("failed copy blocked the follower or credited uncopied rows")
	}
}

// A leader can stop inside a page and then run out of spare pages.
// Credit only the full shared page and let the follower prefill the rest.
func TestPromptForkTailWithoutSparePage(t *testing.T) {
	pool := &metalPagedKV{
		layout: metalKVLayout{seed: 2}, pages: [][]uint32{{0, 1}, nil},
		refs: []int32{1, 1}, pageCache: make([]*metalCachedPage, 2),
		stride: 2, tableHost: make([]float32, 4),
	}
	dec := &batchedMetalDecoder{model: &Decoder{}, paged: pool, minSharedRows: 8, firstPageRows: 31}
	src := &metalBatchSequence{decoder: dec, slot: 0}
	dst := &metalBatchSequence{decoder: dec, slot: 1}
	dec.slots = []*metalBatchSequence{src, dst}
	a := &scheduledBatchRequest{history: make([]int, 52), reusePrompt: true, seq: src}
	b := &scheduledBatchRequest{history: make([]int, 54), reusePrompt: true, seq: dst, stream: new(BatchStream)}
	b.history[48] = 1
	var step batchIteration
	running := []*scheduledBatchRequest{a, b}
	if err := step.sharePromptPrefixes(dec, running); err != nil {
		t.Fatal(err)
	}
	if step.prefillEnd[0] != 48 || !step.prefillWait[1] {
		t.Fatal("missing partial-page stop")
	}
	src.length, a.pos = 48, 48
	if err := step.sharePromptPrefixes(dec, running); err != nil {
		t.Fatal(err)
	}
	if step.prefillWait[1] || b.pos != 32 || dst.Len() != 32 || step.metrics.PrefillTokensReused != 32 || b.stream.CachedPromptTokens() != 32 {
		t.Fatalf("position %d, cached %d, metrics %+v", b.pos, b.stream.CachedPromptTokens(), step.metrics)
	}
	if !slices.Equal(pool.pages[1], []uint32{0}) || !slices.Equal(pool.refs, []int32{2, 1}) {
		t.Fatalf("pages %v, references %v", pool.pages, pool.refs)
	}
}

func TestNestedPromptPlan(t *testing.T) {
	for _, name := range []string{"nested", "restored", "fork", "blocked", "long", "first-page", "full-page", "different-pos", "draft", "cold", "background", "recurrent", "unmeasured"} {
		t.Run(name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{}, firstPageRows: 31, minSharedRows: 8}
			length := 48
			switch name {
			case "first-page":
				length = 24
			case "full-page":
				length = 64
			case "recurrent":
				d.model.qwen35 = &qwen35Decoder{}
			case "unmeasured":
				d.firstPageRows = 0
			}
			running := make([]*scheduledBatchRequest, 3)
			for i, extra := range []int{1, 7, 0} {
				n := length + extra + 1
				if name == "long" && i == 1 {
					n = length + 33
				}
				r := &scheduledBatchRequest{history: make([]int, n), promptLen: n, end: n + 4, reusePrompt: true, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
				r.history[n-1] = i + 1
				if name == "restored" {
					r.pos = 32
				}
				running[i] = r
			}
			switch name {
			case "fork":
				running[2].history[43]++
			case "blocked":
				running[1].stream.tokens <- BatchToken{}
			case "different-pos":
				running[0].pos = 1
			case "draft":
				running[0].drafts = true
			case "cold":
				running[0].reusePrompt = false
			case "background":
				running[0].background = true
			}
			b := batchIteration{mixed: d}
			if err := b.sharePromptPrefixes(d, running); err != nil {
				t.Fatal(err)
			}
			got := slices.Equal(b.prefillWait, []bool{true, false, true}) && b.prefillEnd[1] == length+7
			if got != (name == "nested" || name == "restored") {
				t.Fatalf("wait %v, stops %v", b.prefillWait, b.prefillEnd)
			}
			if got {
				b.build(running, 128, 128, 32, true, true, 256)
				if len(b.prefill) != 1 || b.prefill[0] != running[1] || len(b.groups[0]) != length+7-running[1].pos {
					t.Fatalf("unexpected leader prefill: %d requests, groups %v", len(b.prefill), b.groups)
				}
			}
		})
	}
}

// Two interleaved chains use different leaders. A third unrelated
// request can run immediately, even when it opts out of prompt reuse.
func TestNestedPromptGroups(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{}, firstPageRows: 31, minSharedRows: 8}
	var step batchIteration
	for _, tc := range []struct {
		name          string
		cold, blocked bool
	}{
		{"independent", false, false}, {"uncached", true, false}, {"blocked", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var running []*scheduledBatchRequest
			for i, p := range []struct{ key, length int }{{3, 48}, {1, 59}, {2, 45}, {1, 56}, {3, 51}} {
				n := p.length + 1
				r := &scheduledBatchRequest{history: make([]int, n), promptLen: n, end: n + 4,
					reusePrompt: !tc.cold || i != 2, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
				r.history[0] = p.key
				r.history[n-1] = i + 1
				running = append(running, r)
			}
			if tc.blocked {
				running[4].stream.tokens <- BatchToken{}
			}
			if err := step.sharePromptPrefixes(d, running); err != nil {
				t.Fatal(err)
			}
			wait := []bool{true, false, false, true, false}
			end := []int{0, 59, 0, 0, 51}
			if tc.blocked {
				// The blocked group falls back to its normal page boundary.
				wait[0], wait[4] = false, true
				end[0], end[4] = 32, 0
			}
			if !slices.Equal(step.prefillWait, wait) || !slices.Equal(step.prefillEnd, end) {
				t.Fatalf("wait %v, stops %v", step.prefillWait, step.prefillEnd)
			}
			step.build(running, 256, 256, 32, true, true, 256)
			if len(step.prefill) != 3 {
				t.Fatalf("got %d prefill requests, want 3", len(step.prefill))
			}
		})
	}
}

func TestNestedPromptCachedHeader(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{}, firstPageRows: 31, minSharedRows: 8}
	var step batchIteration
	for _, tc := range []struct {
		name     string
		pos      int
		reuse    bool
		separate bool
	}{
		{"restored", 64, true, true},
		{"uncached bystander", 0, false, true},
		{"cold follower", 0, true, false},
		{"partial follower", 32, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var running []*scheduledBatchRequest
			for i, n := range []int{120, 120, 120, 123, 123} {
				ids := make([]int, n+1)
				if i > 0 {
					ids[64] = 1 + i%2
				}
				r := &scheduledBatchRequest{history: ids, promptLen: n + 1, pos: 64, reusePrompt: true, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
				if i == 0 {
					r.pos, r.reusePrompt = tc.pos, tc.reuse
				}
				running = append(running, r)
			}
			if !tc.separate {
				// Let the existing planner wait for the missing part of the header.
				for _, r := range running[1:] {
					r.pos = tc.pos
				}
			}
			if err := step.sharePromptPrefixes(d, running); err != nil {
				t.Fatal(err)
			}
			got := slices.Equal(step.prefillWait, []bool{false, true, true, false, false}) && slices.Equal(step.prefillEnd, []int{0, 0, 0, 123, 123})
			if got != tc.separate {
				t.Fatalf("wait %v, stops %v", step.prefillWait, step.prefillEnd)
			}
		})
	}
}

func TestShortFirstPageForkLimit(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, paged: &metalPagedKV{}, minSharedRows: 8, shortForkRows: 13, firstPageRows: 17}
	for _, tc := range []struct{ common, want int }{
		{7, 0}, {8, 8}, {12, 12}, {13, 13}, {14, 13}, {15, 13}, {16, 13}, {17, 17}, {18, 17}, {31, 17}, {32, 32}, {48, 48},
	} {
		a := &scheduledBatchRequest{history: make([]int, tc.common+3), reusePrompt: true}
		b := &scheduledBatchRequest{history: make([]int, tc.common+5), reusePrompt: true}
		b.history[tc.common] = 1
		var step batchIteration
		if err := step.sharePromptPrefixes(d, []*scheduledBatchRequest{a, b}); err != nil {
			t.Fatal(err)
		}
		if step.prefillEnd[0] != tc.want || step.prefillWait[1] != (tc.want != 0) {
			t.Errorf("shared %d: stop %d, wait %t, want stop %d", tc.common, step.prefillEnd[0], step.prefillWait[1], tc.want)
		}
	}
}

func TestNestedPromptHeaderChains(t *testing.T) {
	for _, tc := range []string{
		"follower source", "leader source", "partial", "blocked", "advanced",
		"singleton", "divergent", "draft", "short", "unaligned", "missing", "tile", "below tile",
	} {
		t.Run(tc, func(t *testing.T) {
			var running []*scheduledBatchRequest
			for _, n := range []int{120, 120, 123, 123} {
				r := &scheduledBatchRequest{history: make([]int, n+1), promptLen: n + 1, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
				running = append(running, r)
			}
			step := batchIteration{
				prefixOrder: []int{0, 2, 1, 3}, prefixShared: []int{0, 120, 64, 120},
				prefillWait: make([]bool, 4), prefillEnd: make([]int, 4),
			}
			source := 0
			switch tc {
			case "leader source":
				source = 2
			case "partial":
				running[3].pos = 32
			case "blocked":
				running[3].stream.tokens <- BatchToken{}
			case "advanced":
				running[1].pos = 65
			case "singleton":
				step.prefixShared[3] = 64
			case "divergent":
				step.prefixShared[3] = 112
			case "draft":
				running[3].drafts = true
			case "short":
				step.prefixShared[2] = 96
			case "tile":
				step.prefixShared[2] = 112
			case "below tile":
				step.prefixShared[2] = 113
			case "unaligned":
				step.prefixShared[2] = 76
			}
			if tc != "missing" {
				running[source].pos = step.prefixShared[2]
			}
			ok := step.planHeaderChains(running, 0, 4)
			want := false
			switch tc {
			case "follower source", "leader source", "partial", "unaligned", "tile", "short":
				want = true
			}
			if ok != want {
				t.Fatalf("planned %t, want %t", ok, want)
			}
			if !ok {
				if len(step.prefixCandidates) != 0 || slices.Contains(step.prefillWait, true) || slices.Max(step.prefillEnd) != 0 {
					t.Fatal("failed plan changed ordinary fork state")
				}
				return
			}
			if !slices.Equal(step.prefillWait, []bool{true, true, false, false}) || !slices.Equal(step.prefillEnd, []int{0, 0, 123, 123}) {
				t.Fatalf("wait %v, stops %v", step.prefillWait, step.prefillEnd)
			}
			var forks []scheduledPrefixFork
			for _, leader := range running[2:] {
				if leader != running[source] {
					forks = append(forks, scheduledPrefixFork{running[source], leader, step.prefixShared[2]})
				}
			}
			if !slices.Equal(step.prefixCandidates, forks) {
				t.Fatalf("forks %v, want %v", step.prefixCandidates, forks)
			}
		})
	}
}

// Both leaders need private tails. With no spare pages, share only
// the full page and include the remaining header rows in each prefill.
func TestNestedPromptHeaderWithoutSparePage(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{seed: 2, pages: 2}, pages: [][]uint32{{0, 1}, nil, nil, nil},
		refs: []int32{1, 1}, pageCache: make([]*metalCachedPage, 2),
		stride: 4, tableHost: make([]float32, 16),
	}
	d := &batchedMetalDecoder{model: &Decoder{}, paged: p, minSharedRows: 8, firstPageRows: 31}
	var running []*scheduledBatchRequest
	for i, n := range []int{88, 88, 91, 91} {
		seq := &metalBatchSequence{decoder: d, slot: i}
		if i == 0 {
			seq.length = 48
		}
		d.slots = append(d.slots, seq)
		r := &scheduledBatchRequest{
			history: make([]int, n+1), promptLen: n + 1, pos: seq.length,
			reusePrompt: true, seq: seq, stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
		r.history[48] = i % 2
		running = append(running, r)
	}
	var step batchIteration
	if err := step.sharePromptPrefixes(d, running); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(step.prefillWait, []bool{true, true, false, false}) ||
		step.metrics.PrefillTokensReused != 64 || !slices.Equal(p.refs, []int32{3, 1}) {
		t.Fatalf("wait %v, reused %d, refs %v", step.prefillWait, step.metrics.PrefillTokensReused, p.refs)
	}
	for _, r := range running[2:] {
		if r.pos != 32 || r.seq.Len() != 32 || r.stream.CachedPromptTokens() != 32 {
			t.Fatalf("leader position %d, length %d, hit %d", r.pos, r.seq.Len(), r.stream.CachedPromptTokens())
		}
	}
	step.build(running, 256, 256, 32, true, true, 256)
	if len(step.groups) != 2 || len(step.groups[0]) != 59 || len(step.groups[1]) != 59 {
		t.Fatalf("expected two 59-row prefills, got %v", step.groups)
	}
}

func TestSingleDecoderCacheOnlyPrefill(t *testing.T) {
	var consumed []int
	eager := &generation.EagerDecode{Step: func(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
		if !lastOnly || pos != len(consumed) || cacheOnly != (out == nil) {
			t.Fatalf("position %d, lastOnly %v, cacheOnly %v, output size %d", pos, lastOnly, cacheOnly, len(out))
		}
		if (pos < 4) != cacheOnly {
			t.Fatalf("cacheOnly=%v at %d", cacheOnly, pos)
		}
		if !cacheOnly {
			out[2] = 1
		}
		consumed = append(consumed, tokens...)
		return nil
	}}
	d := &singleDecoder{dec: &Decoder{v: 8, maxLen: 16, eager: eager}}
	seq := d.NewSequence()
	defer seq.Release()
	active := []gpudecode.BatchSequence{seq}
	for _, part := range [][]int32{{3, 1}, {5, 4}} {
		if err := cacheBatchPrompts(d, active, [][]int32{part}); err != nil {
			t.Fatal(err)
		}
	}
	if err := cacheBatchPrompts(d, active, [][]int32{{8}}); err == nil || seq.Len() != 4 {
		t.Fatalf("invalid prompt advanced to %d, error %v", seq.Len(), err)
	}
	next, err := d.Prefill(active, [][]int32{{6, 7}})
	if err != nil || !slices.Equal(next, []int32{2}) || seq.Len() != 6 || !slices.Equal(consumed, []int{3, 1, 5, 4, 6, 7}) {
		t.Fatalf("next %v, position %d, consumed %v, error %v", next, seq.Len(), consumed, err)
	}
}
