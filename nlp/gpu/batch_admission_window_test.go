package gpu

import (
	"context"
	"testing"
	"testing/synctest"
	"time"
)

// Run the idle admission window against a virtual clock. No Metal
// commands are needed to exercise queue wakeups and deadline handling.
func TestPromptPeerWindow(t *testing.T) {
	const us = time.Microsecond
	for _, tc := range []struct {
		name string
		want time.Duration
	}{
		{"wide", 500 * us}, {"two-passes", 500 * us}, {"half-budget", 0}, {"token-limit", 0}, {"batch-limit", 0}, {"tile-limit", 0},
		{"three-fit", 500 * us}, {"three-ready", 0}, {"two-fit", 0}, {"no-groups", 0},
		{"alone", 500 * us}, {"age", 150 * us}, {"expired", 0}, {"wake", 500 * us},
		{"peer", 100 * us}, {"queued", 0}, {"closed", 100 * us}, {"canceled", 100 * us},
		{"active", 0}, {"single-slot", 0}, {"short", 0}, {"long", 0}, {"full", 500 * us}, {"budget", 0}, {"prefill", 0}, {"dense", 0}, {"unpaged", 0},
		{"preempted", 0}, {"draft", 0}, {"mtp", 0}, {"mla", 500 * us},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				dec := &batchedMetalDecoder{
					slots: make([]*metalBatchSequence, 4), paged: &metalPagedKV{},
					model: &Decoder{qwen35: &qwen35Decoder{mlx4Experts: true}},
				}
				first := &scheduledBatchRequest{ctx: ctx, promptLen: 198, submitted: time.Now()}
				s := &BatchScheduler{dec: dec, waiting: []*scheduledBatchRequest{first},
					wake: make(chan struct{}, 1), stop: make(chan struct{}),
					cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: 512}}
				switch tc.name {
				case "wide", "two-passes", "half-budget", "token-limit", "batch-limit", "tile-limit":
					// Four 129-token prompts fill a 512-row pass exactly.
					first.promptLen = 129
					dec.model.blocks = []block{{moeBank: tailBank{grouped: true}}}
					s.waiting = append(s.waiting, &scheduledBatchRequest{}, &scheduledBatchRequest{})
					switch tc.name {
					case "two-passes":
						s.cfg.PrefillBatch = 256
					case "half-budget":
						s.cfg.PrefillBatch, s.cfg.TokenBudget = 256, 256
					case "token-limit":
						s.cfg.TokenBudget = 511
					case "batch-limit":
						s.cfg.PrefillBatch = 511
					case "tile-limit":
						first.promptLen++
						s.cfg.TokenBudget, s.cfg.PrefillBatch = 1024, 1024
					}
				case "three-fit", "three-ready", "two-fit", "no-groups":
					s.cfg.PrefillBatch, s.cfg.TokenBudget = 256, 256
					first.promptLen = 74
					dec.model.blocks = []block{{moeBank: tailBank{grouped: tc.name != "no-groups"}}}
					s.waiting = append(s.waiting, &scheduledBatchRequest{})
					if tc.name == "three-ready" {
						s.waiting = append(s.waiting, &scheduledBatchRequest{})
					}
					if tc.name == "two-fit" {
						s.cfg.PrefillBatch = 218
					}
				case "age":
					first.submitted = first.submitted.Add(-350 * us)
				case "expired":
					first.submitted = first.submitted.Add(-time.Millisecond)
				case "single-slot":
					dec.slots = dec.slots[:1]
				case "budget":
					s.cfg.TokenBudget = 63
				case "prefill":
					s.cfg.PrefillBatch = 63
				case "long":
					first.promptLen = 514
				case "full":
					first.promptLen = 513
				case "short":
					first.promptLen = 32
				case "dense":
					dec.model.qwen35.mlx4Experts = false
				case "unpaged":
					dec.paged = nil
				case "preempted":
					first.preempted = true
				case "draft":
					first.drafts = true
				case "mtp":
					first.mtp = true
				case "queued":
					s.waiting = append(s.waiting, &scheduledBatchRequest{})
				case "mla":
					dec.model.mlaCompact = true
					dec.model.qwen35 = nil
				case "peer", "wake", "closed", "canceled":
					go func() {
						time.Sleep(100 * us)
						s.mu.Lock()
						defer s.mu.Unlock()
						switch tc.name {
						case "peer":
							s.waiting = append(s.waiting, &scheduledBatchRequest{})
						case "closed":
							s.closed = true
							close(s.stop)
						case "canceled":
							cancel()
						}
						s.signal()
					}()
				}
				start := time.Now()
				if tc.name == "active" {
					// Simulate KV pressure so admission returns before slot allocation.
					s.admit(&batchIteration{pressureAt: 1}, []*scheduledBatchRequest{{}})
				} else {
					s.mu.Lock()
					s.waitForPromptPeers()
					s.mu.Unlock()
				}
				if elapsed := time.Since(start); elapsed != tc.want {
					t.Fatalf("waited %v, want %v", elapsed, tc.want)
				}
			})
		})
	}
}

func TestGroupedPromptSpans(t *testing.T) {
	for _, tc := range []struct {
		rows []int
		want bool
	}{
		{nil, false},
		{[]int{74}, false},
		{[]int{32, 32}, true},
		{[]int{32, 31, 32}, false},
		{[]int{73, 73, 73}, true},
		{[]int{32, 32, 32, 32, 32, 32, 32}, true},
	} {
		spans := make([]metalTokenSpan, len(tc.rows))
		for i, n := range tc.rows {
			spans[i].rows = n
		}
		if got := groupedPromptSpans(spans); got != tc.want {
			t.Errorf("rows %v: got %t, want %t", tc.rows, got, tc.want)
		}
	}
}
