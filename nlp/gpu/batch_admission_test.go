package gpu

import (
	"context"
	"fmt"
	"io"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

func ExampleAdmissionState() {
	state := AdmissionState{Running: 2, KVTokens: 1024, ShortestKV: 512, CandidatePrompt: 512, StepEWMA: 60 * time.Millisecond}
	fmt.Println(state.Running+1, state.KVTokens+state.CandidatePrompt)
	// Output:
	// 3 1536
}

// The scripted cost increases with both width and occupied context. A
// 100 ms iteration gives each stream the required 10 tokens per second.
func scriptedAdmission(state AdmissionState) bool {
	step := time.Duration(40*(state.Running+1)+3*(state.KVTokens+state.CandidatePrompt)) * time.Millisecond
	return step <= 100*time.Millisecond
}

func admissionObservation(t *testing.T, ctx context.Context, states <-chan AdmissionState, want func(AdmissionState) bool) AdmissionState {
	t.Helper()
	for {
		select {
		case got := <-states:
			if want(got) {
				return got
			}
		case <-ctx.Done():
			t.Fatal("scheduler did not evaluate the expected queued request")
		}
	}
}

func expectTokens(t *testing.T, ctx context.Context, stream *BatchStream, next, count int) {
	t.Helper()
	for i := range count {
		got, err := stream.Next(ctx)
		if err != nil || got != next+i {
			t.Fatalf("token %d: got %d,%v, want %d", i, got, err, next+i)
		}
	}
}

func TestAdmissionFloorLimitsShortRequests(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	states := make(chan AdmissionState, 32)
	scheduler, err := NewBatchScheduler(&schedulerTestDecoder{slots: 4}, BatchSchedulerConfig{
		Admit: func(state AdmissionState) bool {
			select {
			case states <- state:
			default:
			}
			return scriptedAdmission(state)
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()

	first, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{9, 10}, MaxNew: 5})
	if err != nil {
		t.Fatal(err)
	}
	expectTokens(t, ctx, first, 11, 1)
	second, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{20}, MaxNew: 4})
	if err != nil {
		t.Fatal(err)
	}
	expectTokens(t, ctx, second, 21, 1)
	third, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{30}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	state := admissionObservation(t, ctx, states, func(s AdmissionState) bool { return s.Running == 2 })
	if state.StepEWMA <= 0 || state.KVTokens < 3 || state.ShortestKV < 1 || state.ShortestKV > state.KVTokens/2 || state.CandidatePrompt != 1 {
		t.Fatalf("incomplete admission state: %+v", state)
	}
	select {
	case token := <-third.tokens:
		t.Fatalf("admitted a third sequence below the floor: %+v", token)
	default:
	}
	expectTokens(t, ctx, first, 12, 4)
	expectTokens(t, ctx, third, 31, 1)
	expectTokens(t, ctx, second, 22, 3)
}

func TestLongAdmissionWaitsInFIFOWithoutPreemption(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	states := make(chan AdmissionState, 32)
	preempt := make(chan struct{}, 1)
	scheduler, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{
		Admit: func(state AdmissionState) bool {
			select {
			case states <- state:
			default:
			}
			return scriptedAdmission(state)
		},
		Preempt: func(BatchMetrics) bool {
			select {
			case preempt <- struct{}{}:
			default:
			}
			return true
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()

	first, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{9, 10}, MaxNew: 4})
	if err != nil {
		t.Fatal(err)
	}
	expectTokens(t, ctx, first, 11, 1)

	longPrompt := make([]int, 16)
	longPrompt[len(longPrompt)-1] = 50
	long, err := scheduler.Submit(ctx, BatchRequest{Prompt: longPrompt, MaxNew: 3})
	if err != nil {
		t.Fatal(err)
	}
	admissionObservation(t, ctx, states, func(s AdmissionState) bool { return s.CandidatePrompt == 16 })
	short, err := scheduler.Submit(ctx, BatchRequest{Prompt: []int{70}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}

	expectTokens(t, ctx, first, 12, 3)
	expectTokens(t, ctx, long, 51, 1)
	admissionObservation(t, ctx, states, func(s AdmissionState) bool {
		return s.CandidatePrompt == 1 && s.KVTokens >= len(longPrompt)
	})
	select {
	case <-preempt:
		t.Fatal("a denied admission displaced a running sequence")
	case token := <-short.tokens:
		t.Fatalf("short request bypassed the long request: %+v", token)
	default:
	}
	expectTokens(t, ctx, long, 52, 2)
	expectTokens(t, ctx, short, 71, 1)
	if _, err := short.Next(ctx); err != io.EOF {
		t.Fatalf("short request completion: %v", err)
	}
}

func TestBatchSchedulerObservesOrdinaryDecodePositions(t *testing.T) {
	dec := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
	observed := make(chan DecodeTiming, 16)
	scheduler, err := NewBatchScheduler(dec, BatchSchedulerConfig{
		Speculative:   SpeculativeOff,
		ObserveDecode: func(sample DecodeTiming) { observed <- sample },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()
	stream, err := scheduler.Submit(t.Context(), BatchRequest{Prompt: []int{1, 2, 3, 4}, MaxNew: 4})
	if err != nil {
		t.Fatal(err)
	}
	expectTokens(t, t.Context(), stream, 5, 4)
	for pos := 3; pos <= 6; pos++ {
		select {
		case sample := <-observed:
			if sample.KVTokens != pos || sample.Streams != 1 || sample.Step <= 0 {
				t.Fatalf("unexpected decode sample: %+v", sample)
			}
		default:
			t.Fatalf("no ordinary timing at position %d", pos)
		}
	}
	select {
	case extra := <-observed:
		t.Fatalf("prompt evaluation generated a decode sample: %+v", extra)
	default:
	}
}

type timingDecoder struct {
	schedulerTestDecoder
	result *timingLogits
}

func (d *timingDecoder) Logits(_ []gpudecode.BatchSequence, _ []int32) (gpudecode.BatchLogits, error) {
	return d.result, nil
}

type timingLogits struct {
	gpudecode.BatchLogits
	freed bool
	err   error
}

func (*timingLogits) Rows() int { return 1 }
func (*timingLogits) Cols() int { return 2 }
func (l *timingLogits) DownloadF32(dst []float32) error {
	dst[1] = 1
	return l.err
}
func (l *timingLogits) Free() { l.freed = true }

func TestBatchSampledDecodeTiming(t *testing.T) {
	for _, fail := range []bool{false, true} {
		result := &timingLogits{}
		if fail {
			result.err = io.ErrUnexpectedEOF
		}
		dec := &timingDecoder{result: result}
		r := &scheduledBatchRequest{
			ctx: t.Context(), history: []int{1, 1, 1}, pos: 2, end: 6,
			sampler: nlp.NewSampler(1, nlp.WithTopK(1)), logprobs: -1,
			stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
		calls := 0
		b := batchIteration{
			ready: []*scheduledBatchRequest{r}, seqs: []gpudecode.BatchSequence{nil}, tokens: []int32{1},
			observeDecode: func(m DecodeTiming) {
				calls++
				if !result.freed || len(r.history) != 4 || r.history[3] != 1 {
					t.Error("measured before sampling completed")
				}
				if m.Streams != 1 || m.KVTokens != 2 || m.Step <= 0 {
					t.Errorf("unexpected timing %+v", m)
				}
			},
		}
		err := b.execute(dec, nil, true, SpeculativeOff)
		if err != result.err || !result.freed || (fail && calls != 0) || (!fail && calls != 1) {
			t.Fatalf("fail=%v: err=%v freed=%v observations=%d", fail, err, result.freed, calls)
		}
	}
}
