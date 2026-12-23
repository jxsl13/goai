package gpu

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type mtpAdmissionDecoder struct {
	schedulerTestDecoder
	draftAdmissions int
}

func (d *mtpAdmissionDecoder) enableMTP() error { return nil }

func (d *mtpAdmissionDecoder) mtpSlots() int { return d.slots }

func (d *mtpAdmissionDecoder) newSequenceForMTP([]int) gpudecode.BatchSequence {
	seq := d.NewSequence()
	if seq != nil {
		d.draftAdmissions++
	}
	return seq
}

func (d *mtpAdmissionDecoder) verifyMTP([]gpudecode.BatchSequence, []int32, []int) ([][]int, []int, error) {
	panic("admission test does not decode")
}

func (d *mtpAdmissionDecoder) decodeBesideMTP([]gpudecode.BatchSequence, []int32) ([]int32, time.Duration, error) {
	panic("admission test does not decode")
}

// A paused gate admits requests without a draft cache until its probe is due,
// for the number of streams that will run.
func TestMTPAdmissionFollowsGate(t *testing.T) {
	for _, tc := range []struct {
		name      string
		waiting   int
		gate      int
		generated uint64
		want      int
	}{
		{"paused", 1, 1, 99, 0}, {"probe due", 1, 1, 200, 1}, {"other batch size", 2, 1, 99, 2}, {"both paused", 2, 2, 99, 0},
	} {
		dec := &mtpAdmissionDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 4}}
		s := &BatchScheduler{dec: dec, mtpSlots: 4, cfg: BatchSchedulerConfig{TokenBudget: 32, Speculative: SpeculativeMTP}}
		for range tc.waiting {
			s.waiting = append(s.waiting, &scheduledBatchRequest{ctx: t.Context(), mtp: true, history: []int{1}, stream: new(BatchStream)})
		}
		step := new(batchIteration)
		step.mtpGates[tc.gate] = mtpGate{paused: true, probeAt: 100}
		step.metrics.Generated = tc.generated
		if active := s.admit(step, nil); len(active) != tc.waiting || dec.draftAdmissions != tc.want {
			t.Fatalf("%s: %d active, %d drafted, want %d and %d", tc.name, len(active), dec.draftAdmissions, tc.waiting, tc.want)
		}
	}
}

// A policy that admits fewer streams than there are slots decides which gate
// a queued request belongs to.
func TestMTPAdmissionUsesPolicyLimit(t *testing.T) {
	dec := &mtpAdmissionDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 4}}
	limit := 1
	s := &BatchScheduler{dec: dec, mtpSlots: 4, cfg: BatchSchedulerConfig{
		TokenBudget: 32, Speculative: SpeculativeMTP,
		Admit: func(state AdmissionState) bool { return state.Running < limit },
	}}
	submit := func(n int) {
		for range n {
			s.waiting = append(s.waiting, &scheduledBatchRequest{ctx: t.Context(), mtp: true, history: []int{1}, stream: new(BatchStream)})
		}
	}
	submit(10)
	step := new(batchIteration)
	step.mtpGates[1] = mtpGate{paused: true, probeAt: 100}
	next := func(name string, active, drafted int) {
		t.Helper()
		before := dec.draftAdmissions
		running := s.admit(step, nil)
		if len(running) != active || dec.draftAdmissions-before != drafted {
			t.Fatalf("%s: %d active, %d drafted, want %d and %d", name, len(running), dec.draftAdmissions-before, active, drafted)
		}
		for _, r := range running {
			r.seq.Release()
		}
	}
	next("limit unknown", 1, 1)
	next("paused", 1, 0)
	step.metrics.Generated = 200
	next("probe due", 1, 1)
	step.mtpGates[1] = mtpGate{paused: true, probeAt: 1000}
	limit = 2
	next("raised limit", 2, 1)
	next("two streams", 2, 2)
	limit = 1
	next("lowered limit", 1, 1)
	limit = 4
	next("drained queue", 2, 1)
	submit(2)
	next("limit forgotten", 2, 2)
}

func TestMTPAdmissionDistinguishesQueueFromActiveCapacity(t *testing.T) {
	for _, tc := range []struct {
		slots, wantDraftAdmissions int
	}{{4, 4}, {16, 0}} {
		dec := &mtpAdmissionDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: tc.slots}}
		s := &BatchScheduler{
			dec: dec, mtpSlots: tc.slots,
			cfg: BatchSchedulerConfig{TokenBudget: 32, Speculative: SpeculativeMTP},
		}
		for range 16 {
			s.waiting = append(s.waiting, &scheduledBatchRequest{
				ctx: context.Background(), mtp: true, stream: new(BatchStream),
			})
		}
		if active := s.admit(new(batchIteration), nil); len(active) != tc.slots || dec.draftAdmissions != tc.wantDraftAdmissions {
			t.Fatalf("%d slots with 16 queued: %d active and %d drafted, want %d active and %d drafted",
				tc.slots, len(active), dec.draftAdmissions, tc.slots, tc.wantDraftAdmissions)
		}
	}
}

// Only the request with the lowest acceptance stops drafting.
func TestMTPStopsLeastAcceptedRequest(t *testing.T) {
	request := func(mtp bool, proposed, accepted int) *scheduledBatchRequest {
		r := &scheduledBatchRequest{mtp: mtp, seq: &schedulerTestSequence{}, stream: new(BatchStream)}
		for i := range proposed {
			r.mtpAccepted.observe(1, min(1, accepted*(i+1)/proposed-accepted*i/proposed))
		}
		return r
	}
	finished := request(true, 9, 0)
	finished.seq = nil
	ready := []*scheduledBatchRequest{request(true, 10, 9), request(false, 9, 0), finished, request(true, 100, 60), request(true, 0, 0)}
	pauseMTP(leastAccepted(ready))
	for i, want := range []bool{true, false, true, false, true} {
		if ready[i].mtp != want {
			t.Fatalf("request %d drafts: %v, want %v", i, ready[i].mtp, want)
		}
	}
	if left := leastAccepted(ready[1:3]); len(left) != 0 {
		t.Fatalf("stopped a request that does not draft")
	}
}

// losingMTPDecoder rejects every draft and takes three ordinary steps for it.
type losingMTPDecoder struct {
	mtpAdmissionDecoder
	drafted, plain int
}

func (d *losingMTPDecoder) verifyMTP(seqs []gpudecode.BatchSequence, _ []int32, _ []int) ([][]int, []int, error) {
	d.drafted++
	time.Sleep(3 * time.Millisecond)
	return [][]int{{1}}, []int{1}, nil
}

func (d *losingMTPDecoder) decodeBesideMTP([]gpudecode.BatchSequence, []int32) ([]int32, time.Duration, error) {
	d.plain++
	return []int32{1}, time.Millisecond, nil
}

func TestMTPStepStopsLosingRequest(t *testing.T) {
	dec := &losingMTPDecoder{}
	b := new(batchIteration)
	b.tokenBudget = 32
	for request := 1; request <= mtpLosingRequests; request++ {
		r := &scheduledBatchRequest{
			ctx: t.Context(), mtp: true, history: []int{1, 1}, pos: 1, promptLen: 2, end: 1000, logprobs: -1,
			seq: &schedulerTestSequence{}, stream: &BatchStream{tokens: make(chan BatchToken, 1000)},
		}
		b.ready, b.seqs, b.tokens = []*scheduledBatchRequest{r}, []gpudecode.BatchSequence{r.seq}, []int32{1}
		for r.mtp {
			if used, err := b.mtpStep(dec); !used || err != nil {
				t.Fatalf("request %d: used %v, %v", request, used, err)
			}
			if len(r.history) > 100 {
				t.Fatalf("request %d still drafts after %d losing cycles", request, dec.drafted)
			}
		}
		if b.metrics.MTPPauses != uint64(request) {
			t.Fatalf("%d pauses after %d losing requests", b.metrics.MTPPauses, request)
		}
		if used, err := b.mtpStep(dec); used || err != nil {
			t.Fatalf("a stopped request drafts again: %v, %v", used, err)
		}
	}
	if dec.plain == 0 || b.mtpGates[1].admits(1, b.metrics.Generated) {
		t.Fatalf("%d ordinary steps; the gate admits another draft after %d losses", dec.plain, mtpLosingRequests)
	}
	// A request that was admitted before the pause stops at its next step.
	r := &scheduledBatchRequest{ctx: t.Context(), mtp: true, history: []int{1, 1}, pos: 1, end: 1000, stream: &BatchStream{tokens: make(chan BatchToken, 8)}}
	b.ready = []*scheduledBatchRequest{r}
	drafted := dec.drafted
	if used, err := b.mtpStep(dec); used || err != nil || r.mtp || dec.drafted != drafted {
		t.Fatalf("a paused gate still drafts: used %v, request %v, %v", used, r.mtp, err)
	}
}

// acceptingMTPDecoder accepts every draft in cycles of equal cost.
type acceptingMTPDecoder struct {
	losingMTPDecoder
	depths []int
}

func (d *acceptingMTPDecoder) verifyMTP(_ []gpudecode.BatchSequence, _ []int32, depths []int) ([][]int, []int, error) {
	d.depths = append(d.depths, depths[0])
	time.Sleep(time.Millisecond)
	return [][]int{slices.Repeat([]int{1}, depths[0]+1)}, slices.Clone(depths), nil
}

// Drafting always wins against such a slow step. Otherwise a coarse clock
// could show a loss, which ends the trial of the depths.
func (d *acceptingMTPDecoder) decodeBesideMTP([]gpudecode.BatchSequence, []int32) ([]int32, time.Duration, error) {
	return []int32{1}, time.Minute, nil
}

// A cycle must neither pass the token limit nor block on a slow reader.
func TestMTPStepDraftsDeeperWithinLimits(t *testing.T) {
	for _, tc := range []struct {
		name             string
		output, capacity int
		want             []int
	}{
		// All cases end within the trial of the depths, whose course does
		// not depend on the measured times.
		{"exact fit", 14, 100, []int{1, 1, 1, 2, 3}},
		{"token limit", 13, 100, []int{1, 1, 1, 2, 2}},
		{"stream capacity", 100, 13, []int{1, 1, 1, 2, 2}},
		{"row budget", 11, 100, []int{1, 1, 1, 1, 1}},
	} {
		dec := new(acceptingMTPDecoder)
		b := new(batchIteration)
		b.tokenBudget = 32
		if tc.name == "row budget" {
			b.tokenBudget = 2
		}
		r := &scheduledBatchRequest{
			ctx: t.Context(), mtp: true, history: []int{1}, promptLen: 1, end: 1 + tc.output, logprobs: -1, stopWake: func() bool { return true },
			seq: &schedulerTestSequence{owner: &dec.schedulerTestDecoder}, stream: &BatchStream{tokens: make(chan BatchToken, tc.capacity)},
		}
		b.ready, b.seqs, b.tokens = []*scheduledBatchRequest{r}, []gpudecode.BatchSequence{r.seq}, []int32{1}
		for r.seq != nil {
			if used, err := b.mtpStep(dec); err != nil {
				t.Fatal(err)
			} else if !used {
				break
			}
		}
		if !slices.Equal(dec.depths, tc.want) {
			t.Errorf("%s: depths %v, want %v", tc.name, dec.depths, tc.want)
		}
	}
}
