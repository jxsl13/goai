package gpu

import (
	"context"
	"testing"
)

// Use the actual admission and removal loop. This decoder exposes a
// resident prefix estimate without needing a GPU for policy tests.
type queueTestDecoder struct {
	schedulerTestDecoder
	cached map[int]int
}

func (d *queueTestDecoder) queueSlots() int                          { return d.slots }
func (d *queueTestDecoder) queuePrefix(r *scheduledBatchRequest) int { return d.cached[r.history[0]] }

func TestQueueWindowBound(t *testing.T) {
	dec := &queueTestDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 2}, cached: map[int]int{2: 3}}
	s, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 2,
		Admit: func(state AdmissionState) bool { return state.CandidatePrompt <= 4 }})
	if err != nil {
		t.Fatal(err)
	}
	submit := func(id, n, priority int) *scheduledBatchRequest {
		ids := make([]int, n)
		ids[0] = id
		_, err := s.Submit(t.Context(), BatchRequest{Prompt: ids, MaxNew: 1, Priority: priority})
		if err != nil {
			t.Fatal(err)
		}
		return s.waiting[len(s.waiting)-1]
	}
	var step batchIteration
	first := submit(1, 1, 0)
	running := s.admit(&step, nil)
	if len(running) != 1 || running[0] != first {
		t.Fatal("failed to populate first slot")
	}
	head := submit(0, 8, 0)
	for i := range maxAdmissionBypasses {
		short := submit(2, 4, 10)
		running = s.admit(&step, running)
		if len(running) != 2 || running[1] != short || head.bypasses != i+1 {
			t.Fatalf("bypass %d: running %d skips %d", i, len(running), head.bypasses)
		}
		short.finish(nil)
		running = running[:1]
	}
	later := submit(2, 4, 100)
	running = s.admit(&step, running)
	if len(running) != 1 || s.waiting[0] != head || s.waiting[1] != later {
		t.Fatal("a later request exceeded the bypass bound")
	}
	first.finish(nil)
	running = s.admit(&step, nil)
	if len(running) == 0 || running[0] != head {
		t.Fatal("large head did not take next available admission")
	}
	for _, r := range running {
		r.finish(nil)
	}
	for _, r := range s.waiting {
		r.finish(nil)
	}
}

func TestQueueWindowOrdering(t *testing.T) {
	dec := &queueTestDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 4}, cached: map[int]int{2: 7}}
	s, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 4})
	if err != nil {
		t.Fatal(err)
	}
	add := func(id, n, priority, expected int) {
		ids := make([]int, n)
		ids[0] = id
		_, err := s.Submit(t.Context(), BatchRequest{Prompt: ids, MaxNew: 16, Priority: priority, ExpectedOutputTokens: expected})
		if err != nil {
			t.Fatal(err)
		}
	}
	add(1, 6, 0, 1)
	add(2, 8, 0, 12)
	add(2, 8, 0, 2)
	add(3, 3, 1, 9)
	var step batchIteration
	step.admitLimit = 1 // a past MTP policy cap is not current contention
	pick := func() int { return s.selectAdmission(&step, nil, AdmissionState{}, s.waiting) }
	if got := pick(); got != 0 {
		t.Fatalf("spare capacity chose %d", got)
	}
	add(4, 4, 0, 3)
	if got := pick(); got != 3 {
		t.Fatalf("priority chose %d", got)
	}
	s.waiting[3].priority = 0
	if got := pick(); got != 2 {
		t.Fatalf("cached cost/output estimate chose %d", got)
	}
	step.metrics.PrefillTokens = 128
	for _, r := range s.waiting {
		r.queuedAtWork = 128
	}
	s.waiting[1].queuedAtWork = 127
	if got := pick(); got != 1 {
		t.Fatalf("ageing chose %d", got)
	}
	clear(dec.cached)
	if got := pick(); got != 0 {
		t.Fatalf("cold inputs lost FIFO: %d", got)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	s.waiting[1].ctx = ctx
	s.waiting[1].priority = 9
	if got := pick(); got != 0 {
		t.Fatalf("cancelled entry won: %d", got)
	}

	for len(s.waiting) < admissionWindow {
		add(4, 4, 0, 0)
	}
	add(5, 2, 100, 0)
	if got := pick(); got != 0 {
		t.Fatalf("request beyond admission window won: %d", got)
	}
	for _, r := range s.waiting {
		r.finish(nil)
	}
}

// A recurrent slot may share token IDs beyond the last state it can
// restore. A dense slot can rewind to every matched KV row.
func TestQueueEstimateRespectsCheckpoint(t *testing.T) {
	live := []int{1, 2, 3, 4, 5, 6}
	b := batchedMetalDecoder{model: &Decoder{}, slots: make([]*metalBatchSequence, 1),
		prefixes: []metalSlotPrefix{{live: live}}}
	r := scheduledBatchRequest{history: []int{1, 2, 3, 4, 9, 10}, reusePrompt: true}
	if got := b.queuePrefix(&r); got != 4 {
		t.Fatalf("dense estimated %d, want four KV rows", got)
	}
	b.model.qwen35 = new(qwen35Decoder)
	if got := b.queuePrefix(&r); got != 0 {
		t.Fatalf("recurrent model credited %d rows without a state", got)
	}
	b.prefixes[0].blocks = []metalBlockCheckpoint{{length: 2}, {length: 5}}
	if got := b.queuePrefix(&r); got != 2 {
		t.Fatalf("recurrent estimate %d, want checkpoint at two", got)
	}
	b.prefixes[0].lora = "different adapter"
	if got := b.queuePrefix(&r); got != 0 {
		t.Fatalf("credited %d rows under a different adapter", got)
	}
}
