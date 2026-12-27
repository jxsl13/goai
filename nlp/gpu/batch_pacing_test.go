package gpu

import (
	"testing"
	"time"
)

// pacedLoad runs the scheduler's step builder on one decoding stream and one
// long prompt. It returns the step times and the prompt rows of each step.
func pacedLoad(target time.Duration, steps int, plain, mixed time.Duration) (times []time.Duration, rows []int) {
	decoding := &scheduledBatchRequest{history: []int{1, 2}, pos: 1, lastToken: time.Now(), end: 1 << 20,
		stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	prompt := &scheduledBatchRequest{history: make([]int, 32*steps+1), end: 1 << 20,
		stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	b := batchIteration{targetStep: target}
	b.stepCredit = b.creditLimit()
	for range steps {
		b.build([]*scheduledBatchRequest{decoding, prompt}, 64, 512, 32, true, false, 1<<20)
		elapsed, n := plain, 0
		if len(b.prefill) > 0 {
			elapsed, n = mixed, len(b.groups[1])
			prompt.pos += n
		}
		b.payStep(elapsed)
		times, rows = append(times, elapsed), append(rows, n)
	}
	return times, rows
}

func mean(times []time.Duration) time.Duration {
	var sum time.Duration
	for _, t := range times {
		sum += t
	}
	return sum / time.Duration(len(times))
}

func TestPacedPromptSteps(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name          string
		target        time.Duration
		plain, mixed  time.Duration
		first         int           // steps before the first one without prompt rows
		average       time.Duration // of the last 200 steps, at most
		pauses, atMin int           // steps without prompt rows, at most and at least
	}{
		{"off", 0, 50 * ms, 140 * ms, 1000, 140 * ms, 0, 0},
		// 20 targets of credit pay for 50 steps that are 40 ms too long.
		{"long prompts", 100 * ms, 50 * ms, 140 * ms, 51, 100 * ms, 500, 300},
		{"steps below the target", 100 * ms, 50 * ms, 90 * ms, 1000, 90 * ms, 0, 0},
		// Pauses cannot reach the target. Prompts still get every second step.
		{"slow decode", 100 * ms, 120 * ms, 200 * ms, 20, 160 * ms, 500, 480},
	} {
		times, rows := pacedLoad(tc.target, 1000, tc.plain, tc.mixed)
		first, pauses := len(rows), 0
		for i, n := range rows {
			if n != 0 {
				continue
			}
			first = min(first, i)
			pauses++
			if i > 0 && rows[i-1] == 0 {
				t.Fatalf("%s: two steps in a row without prompt rows at %d", tc.name, i)
			}
		}
		if first < tc.first || first > tc.first+1 && tc.first < 1000 {
			t.Errorf("%s: first pause at step %d, want %d", tc.name, first, tc.first)
		}
		if got := mean(times[800:]); got > tc.average+ms {
			t.Errorf("%s: average step %s, want at most %s", tc.name, got, tc.average)
		}
		if pauses > tc.pauses || pauses < tc.atMin {
			t.Errorf("%s: %d pauses, want %d to %d", tc.name, pauses, tc.atMin, tc.pauses)
		}
	}
}

func TestPacingNeedsDecodingStream(t *testing.T) {
	prompt := &scheduledBatchRequest{history: make([]int, 4096), end: 1 << 20,
		stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	b := batchIteration{targetStep: time.Millisecond, stepCredit: -time.Second}
	for range 4 {
		b.build([]*scheduledBatchRequest{prompt}, 64, 512, 32, true, false, 1<<20)
		if len(b.prefill) != 1 {
			t.Fatal("a prompt paused without a stream to protect")
		}
		prompt.pos += len(b.groups[0])
	}
}

func TestSchedulerRejectsNegativeTargetStep(t *testing.T) {
	if _, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{TargetStep: -1}); err == nil {
		t.Fatal("accepted a negative target step")
	}
}
