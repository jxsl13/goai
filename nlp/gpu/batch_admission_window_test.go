package gpu

import (
	"context"
	"strings"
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
		{"dense-idle", 0}, {"dense-recent", 500 * us}, {"dense-queued", 500 * us},
		{"dense-enough", 0}, {"dense-room", 500 * us}, {"dense-cache", 500 * us}, {"dense-budget", 0},
		{"dense-cache-idle", 0}, {"dense-cache-queued", 500 * us}, {"dense-cache-media", 0},
		{"full-two-passes", 500 * us}, {"over-two-passes", 0}, {"wide-no-groups", 0},
		{"wide", 500 * us}, {"two-passes", 500 * us}, {"half-budget", 500 * us}, {"below-half", 0}, {"token-limit", 0}, {"batch-limit", 0}, {"tile-limit", 0},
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
				var lastShared time.Time
				switch tc.name {
				case "dense-idle", "dense-recent", "dense-queued", "dense-enough", "dense-room", "dense-cache", "dense-budget",
					"dense-cache-idle", "dense-cache-queued", "dense-cache-media":
					dec.model.qwen35.mlx4Experts = false
					dec.sampleRowLimit = 64
					first.promptLen = 16
					first.reusePrompt = strings.HasPrefix(tc.name, "dense-cache")
					lastShared = time.Now()
					switch tc.name {
					case "dense-idle", "dense-cache-idle":
						lastShared = lastShared.Add(-time.Second)
					case "dense-queued", "dense-cache-queued":
						lastShared = time.Time{}
						s.waiting = append(s.waiting, &scheduledBatchRequest{})
					case "dense-enough", "dense-room":
						first.promptLen = 56
						if tc.name == "dense-room" {
							first.promptLen = 32
						}
						s.waiting = append(s.waiting, &scheduledBatchRequest{})
					case "dense-cache-media":
						first.media = []mediaSpan{{}}
					case "dense-budget":
						s.cfg.TokenBudget = 31
					}
				case "full-two-passes", "over-two-passes", "wide-no-groups":
					// Three requests are queued. A fourth fits after reserving
					// one sampling row per prompt at 257 tokens but not 258.
					first.promptLen = 257
					if tc.name == "over-two-passes" {
						first.promptLen++
					}
					dec.model.blocks = []block{{moeBank: tailBank{grouped: tc.name != "wide-no-groups"}}}
					s.waiting = append(s.waiting, &scheduledBatchRequest{}, &scheduledBatchRequest{})
				case "wide", "two-passes", "half-budget", "below-half", "token-limit", "batch-limit", "tile-limit":
					// Four 129-token prompts fill a 512-row pass exactly.
					first.promptLen = 129
					dec.model.blocks = []block{{moeBank: tailBank{grouped: true}}}
					s.waiting = append(s.waiting, &scheduledBatchRequest{}, &scheduledBatchRequest{})
					switch tc.name {
					case "two-passes":
						s.cfg.PrefillBatch = 256
					case "half-budget":
						s.cfg.PrefillBatch, s.cfg.TokenBudget = 256, 256
					case "below-half":
						s.cfg.TokenBudget = 255
					case "token-limit":
						s.cfg.TokenBudget = 511
					case "batch-limit":
						s.cfg.PrefillBatch = 511
					case "tile-limit":
						first.promptLen++
						s.cfg.TokenBudget, s.cfg.PrefillBatch = 1024, 1024
					}
				case "three-fit", "three-ready", "two-fit", "no-groups":
					s.cfg.PrefillBatch, s.cfg.TokenBudget = 255, 255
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
					s.waitForPromptPeers(lastShared, false)
					s.mu.Unlock()
				}
				if elapsed := time.Since(start); elapsed != tc.want {
					t.Fatalf("waited %v, want %v", elapsed, tc.want)
				}
			})
		})
	}
}

func TestMLX4PromptGrouping(t *testing.T) {
	for _, tc := range []struct {
		rows                      []int
		decode                    int
		pagedCache, grouped, fp32 bool
	}{
		{nil, 32, true, false, false},
		{[]int{23}, 0, true, false, false},
		{[]int{24}, 0, true, true, false},
		{[]int{12, 12}, 0, true, true, false},
		{[]int{7, 7, 7, 7}, 0, true, true, false},
		{[]int{31}, 0, false, false, false},
		{[]int{31}, 1, true, false, false},
		{[]int{32}, 0, true, true, true},
		{[]int{128, 128}, 0, true, false, false},
		{[]int{74}, 0, false, true, true},
		{[]int{32, 32}, 0, true, true, true},
		{[]int{32, 31}, 0, true, true, false},
		{[]int{16, 16}, 0, true, true, false},
		{[]int{73, 73, 73}, 0, true, true, false},
		{[]int{8, 8, 8, 8}, 0, true, true, false},
		{[]int{8, 8, 8, 8}, 0, false, false, false},
		{[]int{32, 32}, 1, true, false, false},
	} {
		spans := make([]metalTokenSpan, len(tc.rows))
		start := tc.decode
		for i, n := range tc.rows {
			spans[i] = metalTokenSpan{start: start, rows: n}
			start += n
		}
		grouped, fp32 := mlx4PromptGrouping(start, spans, tc.pagedCache)
		if grouped != tc.grouped || fp32 != tc.fp32 {
			t.Errorf("%+v: grouped=%t fp32=%t", tc, grouped, fp32)
		}
	}
}

func TestMLX4PeerPassBudget(t *testing.T) {
	// The last token of each request stays reserved for decode.
	for _, limit := range []int{256, 512} {
		checkPeerPassBudget(t, limit)
	}
}

func checkPeerPassBudget(t *testing.T, limit int) {
	t.Helper()
	const peers = 8
	perPeer := limit / peers
	running := make([]*scheduledBatchRequest, peers)
	for i := range running {
		running[i] = &scheduledBatchRequest{
			history: make([]int, 2*perPeer),
			stream:  &BatchStream{tokens: make(chan BatchToken, 1)},
		}
	}
	var step batchIteration
	for pass, rows := range []int{perPeer, perPeer - 1} {
		step.build(running, limit, limit, 32, true, true, 2048)
		if len(step.ready) != 0 || len(step.prefill) != len(running) {
			t.Fatalf("pass %d: %d ready, %d prefilling", pass, len(step.ready), len(step.prefill))
		}
		for i, r := range step.prefill {
			if got := len(step.groups[i]); got != rows {
				t.Fatalf("pass %d peer %d: got %d rows, want %d", pass, i, got, rows)
			}
			r.pos += rows
		}
	}
	step.build(running, limit, limit, 32, true, true, 2048)
	if len(step.ready) != len(running) || len(step.prefill) != 0 {
		t.Fatalf("expected all peers ready, got %d", len(step.ready))
	}
}

func TestMLX4PromptSampleGrouping(t *testing.T) {
	b := &batchedMetalDecoder{sampleRowLimit: 31, slots: []*metalBatchSequence{{}}}
	for _, tc := range []struct {
		rows, pos int
		verify    bool
		selected  []int
		want      bool
	}{
		{23, 0, false, []int{22}, false},
		{24, 0, false, []int{23}, true},
		{31, 0, false, []int{30}, true},
		{32, 0, false, []int{31}, false},
		{24, 1, false, []int{23}, true},
		{23, 31, false, []int{22}, false},
		{24, 0, true, []int{23}, false},
		{24, 0, false, []int{0}, false},
		{24, 0, false, []int{0, 23}, false},
	} {
		span := metalTokenSpan{pos: tc.pos, rows: tc.rows, verify: tc.verify}
		if b.groupPromptSample(tc.rows, span, tc.selected) != tc.want {
			t.Errorf("unexpected grouping: %+v", tc)
		}
	}
	b.slots[0].media = []mediaSpan{{}}
	if b.groupPromptSample(24, metalTokenSpan{rows: 24}, []int{23}) {
		t.Fatal("grouped a media prompt")
	}
}

func TestDenseBurstDeadline(t *testing.T) {
	for _, tc := range []struct {
		name                string
		rows, slots, queued int
		age, wait           time.Duration
	}{
		{"single", 7, 16, 1, 0, 500 * time.Microsecond},
		{"burst", 7, 16, 2, 0, 3 * time.Millisecond},
		{"third", 96, 16, 2, 0, 3 * time.Millisecond},
		{"arrivals", 7, 16, 1, 0, 3 * time.Millisecond},
		{"aged", 7, 16, 3, time.Millisecond, 2 * time.Millisecond},
		{"expired", 7, 16, 3, 4 * time.Millisecond, 0},
		{"full", 7, 16, 16, 0, 0},
		{"small", 7, 8, 2, 0, 500 * time.Microsecond},
		{"longer", 10, 16, 2, 0, 3 * time.Millisecond},
		{"wide", 16, 16, 2, 0, 3 * time.Millisecond},
		{"over", 17, 16, 2, 0, 500 * time.Microsecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				dec := &batchedMetalDecoder{model: &Decoder{d: 2560, qwen35: &qwen35Decoder{prefillRows: 512}}, slots: make([]*metalBatchSequence, tc.slots), sampleRowLimit: 64, shortPrefillTile: 64}
				if tc.name == "wide" || tc.name == "over" || tc.name == "third" {
					dec.model.d = 2048
				}
				s := &BatchScheduler{dec: dec, waiting: make([]*scheduledBatchRequest, tc.queued), cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: 512}}
				start := time.Now()
				s.waiting[0] = &scheduledBatchRequest{ctx: t.Context(), promptLen: tc.rows, submitted: start.Add(-tc.age)}
				if tc.name == "arrivals" || tc.name == "third" {
					s.wake = make(chan struct{}, 1)
					go func() {
						for _, delay := range []time.Duration{200 * time.Microsecond, time.Millisecond} {
							time.Sleep(delay)
							s.mu.Lock()
							s.waiting = append(s.waiting, &scheduledBatchRequest{})
							s.mu.Unlock()
							s.signal()
						}
					}()
				}
				s.mu.Lock()
				s.waitForPromptPeers(start, false)
				s.mu.Unlock()
				if elapsed := time.Since(start); elapsed != tc.wait {
					t.Fatalf("waited %v, want %v", elapsed, tc.wait)
				}
			})
		})
	}
}

// Collecting a full burst need not put all sampling rows in one pass.
func TestDenseBurstSeparateScoring(t *testing.T) {
	for _, tc := range []struct {
		name                                string
		width, tile, length, queued, budget int
		wait                                time.Duration
	}{
		{"small", 1024, 0, 12, 9, 192, 0},
		{"medium", 2560, 64, 12, 15, 192, 3 * time.Millisecond},
		{"large", 4096, 64, 12, 15, 192, 3 * time.Millisecond},
		{"other-format", 4096, 0, 12, 9, 192, 0},
		{"mlx4", 4096, 0, 12, 15, 192, 3 * time.Millisecond},
		{"mlx4-eight", 4096, 0, 8, 14, 128, 3 * time.Millisecond},
		{"mlx4-thirteen", 4096, 0, 13, 8, 208, 3 * time.Millisecond},
		{"mlx4-full-tile", 4096, 0, 32, 15, 512, 3 * time.Millisecond},
		{"mlx4-thirty-three", 4096, 0, 33, 3, 512, 3 * time.Millisecond},
		{"mlx4-sixty-four", 4096, 0, 64, 7, 512, 3 * time.Millisecond},
		{"mlx4-tile-full", 4096, 0, 64, 8, 512, 0},
		{"mlx4-pair", 4096, 0, 65, 2, 512, 500 * time.Microsecond},
		{"mlx4-last", 4096, 0, 128, 3, 512, 3 * time.Millisecond},
		{"mlx4-over", 4096, 0, 129, 2, 512, 0},
		{"mlx4-four", 4096, 0, 64, 3, 256, 3 * time.Millisecond},
		{"mlx4-three", 4096, 0, 64, 2, 255, 0},
		{"mlx4-long-single", 4096, 0, 64, 1, 512, 500 * time.Microsecond},
		{"other-format-long", 4096, 0, 64, 3, 512, 0},
		{"mlx4-just-fits", 4096, 0, 32, 8, 288, 3 * time.Millisecond},
		{"mlx4-one-short", 4096, 0, 32, 8, 287, 0},
		{"mlx4-budget-full", 4096, 0, 32, 9, 288, 0},
		{"mlx4-limited", 4096, 0, 12, 8, 96, 0},
		{"q4-two", 2048, 64, 33, 3, 512, 3 * time.Millisecond},
		{"q4-four", 2560, 64, 48, 9, 512, 3 * time.Millisecond},
		{"q4-nine", 4096, 64, 64, 7, 512, 3 * time.Millisecond},
		{"q4-full", 4096, 64, 64, 8, 512, 0},
		{"q4-old-limit", 4096, 64, 32, 3, 512, 0},
		{"q4-four-over", 2560, 64, 65, 3, 512, 0},
		{"q4-pair", 4096, 64, 65, 2, 512, 500 * time.Microsecond},
		{"q4-last", 4096, 64, 128, 3, 512, 3 * time.Millisecond},
		{"q4-full-last", 4096, 64, 128, 4, 512, 0},
		{"q4-over", 4096, 64, 129, 2, 512, 0},
		{"q4-budget", 4096, 64, 128, 3, 511, 0},
		{"q4-unsupported", 4096, 0, 96, 3, 512, 0},
		{"q4-just-fits", 4096, 64, 64, 3, 256, 3 * time.Millisecond},
		{"q4-one-short", 4096, 64, 64, 2, 255, 0},
		{"medium-no-tile", 2560, 0, 12, 9, 192, 0},
		{"over", 4096, 64, 13, 8, 512, 0},
		{"nine-clients", 2560, 64, 16, 7, 256, 0},
		{"limited", 2560, 64, 12, 8, 96, 0},
		{"partial", 2560, 64, 12, 7, 96, 500 * time.Microsecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{model: &Decoder{d: tc.width, qwen35: &qwen35Decoder{prefillRows: 512}}, slots: make([]*metalBatchSequence, 16), sampleRowLimit: 64, shortPrefillTile: tc.tile}
				d.mlx4PromptPeers = strings.HasPrefix(tc.name, "mlx4")
				s := &BatchScheduler{dec: d, waiting: make([]*scheduledBatchRequest, tc.queued), cfg: BatchSchedulerConfig{TokenBudget: tc.budget, PrefillBatch: 512}}
				start := time.Now()
				s.waiting[0] = &scheduledBatchRequest{ctx: t.Context(), promptLen: tc.length, submitted: start}
				s.mu.Lock()
				s.waitForPromptPeers(start, false)
				s.mu.Unlock()
				if elapsed := time.Since(start); elapsed != tc.wait {
					t.Fatalf("waited %v, want %v", elapsed, tc.wait)
				}
				if _, rows := d.densePeerLimits(16, tc.length); rows != 112 {
					t.Fatalf("scoring limit %d, want 112", rows)
				}
			})
		})
	}
}

// A repeated prompt and a short extension already have most of their
// recurrent state. Only credit a prefix the decoder can actually restore.
func TestDenseBurstRestoredRows(t *testing.T) {
	for _, tc := range []struct {
		name  string
		saved int
		reuse bool
		wait  time.Duration
	}{
		{"exact", 63, true, 0},
		{"mlx4-exact", 127, true, 0},
		{"mlx4-extension", 122, true, 0},
		{"mlx4-cold", 0, true, 3 * time.Millisecond},
		{"extension", 58, true, 0},
		{"32-left", 32, true, 0},
		{"33-left", 31, true, 3 * time.Millisecond},
		{"no-checkpoint", 0, true, 3 * time.Millisecond},
		{"disabled", 63, false, 3 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				size := 64
				mlx := strings.HasPrefix(tc.name, "mlx4")
				if mlx {
					size = 128
				}
				history := make([]int, size)
				d := &batchedMetalDecoder{
					model:          &Decoder{d: 4096, qwen35: &qwen35Decoder{prefillRows: 512}},
					sampleRowLimit: 64, shortPrefillTile: 64,
					slots: make([]*metalBatchSequence, 8), prefixes: make([]metalSlotPrefix, 8),
				}
				if mlx {
					d.shortPrefillTile = 0
					d.mlx4PromptPeers = true
				}
				d.prefixes[0].live = make([]int, size+6)
				d.prefixes[0].prompt = history[:tc.saved]
				start := time.Now()
				first := &scheduledBatchRequest{ctx: t.Context(), history: history, promptLen: len(history), reusePrompt: tc.reuse, submitted: start}
				s := &BatchScheduler{dec: d, waiting: []*scheduledBatchRequest{first, {}, {}}, cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: 512}}
				s.mu.Lock()
				s.waitForPromptPeers(start, false)
				s.mu.Unlock()
				if elapsed := time.Since(start); elapsed != tc.wait {
					t.Fatalf("waited %v, want %v", elapsed, tc.wait)
				}
			})
		})
	}
}

// A small mixed step would split a group that fits one prompt pass.
func TestDenseBurstFinishShortReplies(t *testing.T) {
	for _, tc := range []struct {
		name                                   string
		active, length, outputs, chunk, budget int
		deferGroup                             bool
	}{
		{"one", 1, 96, 8, 31, 512, true},
		{"four", 4, 128, 8, 32, 508, true},
		{"five", 5, 96, 8, 31, 512, false},
		{"extension", 4, 117, 8, 31, 512, false},
		{"budget", 4, 128, 8, 32, 507, false},
		{"long-reply", 4, 96, 9, 31, 512, false},
		{"fits-mixed", 4, 65, 8, 32, 512, false},
		{"short", 4, 64, 8, 31, 512, false},
		{"large", 4, 129, 8, 31, 512, false},
		{"wide-chunk", 4, 96, 8, 33, 512, false},
		{"other-format", 4, 96, 8, 31, 512, false},
		{"partial", 4, 96, 8, 31, 512, false},
		{"new-decode", 4, 96, 8, 31, 512, false},
		{"dependency", 4, 96, 8, 31, 512, false},
		{"checkpoint", 4, 96, 8, 31, 512, false},
		{"blocked", 4, 96, 8, 31, 512, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{
				model: &Decoder{d: 4096, qwen35: &qwen35Decoder{}},
				paged: &metalPagedKV{}, mlx4PromptPeers: tc.name != "other-format",
			}
			b := batchIteration{mixed: d}
			running := make([]*scheduledBatchRequest, tc.active+4)
			for i := range running {
				r := &scheduledBatchRequest{
					stream:  &BatchStream{tokens: make(chan BatchToken, 1)},
					history: make([]int, tc.length), promptLen: tc.length, end: tc.length + tc.outputs,
				}
				if i < tc.active {
					r.pos = tc.length - 1
				}
				running[i] = r
			}
			last := running[len(running)-1]
			switch tc.name {
			case "extension":
				last.pos = 111
			case "partial":
				last.pos = 1
			case "new-decode":
				running[0], running[tc.active] = running[tc.active], running[0]
			case "blocked":
				running[0].stream.tokens <- BatchToken{}
			case "dependency":
				b.prefillWait = make([]bool, len(running))
				b.prefillWait[len(running)-1] = true
			case "checkpoint":
				b.prefillEnd = make([]int, len(running))
				b.prefillEnd[len(running)-1] = 32
			}
			b.build(running, 512, tc.budget, tc.chunk, true, true, 2048)
			if (len(b.prefill) == 0) != tc.deferGroup || len(b.ready) == 0 {
				t.Fatalf("ready %d, prefill %d", len(b.ready), len(b.prefill))
			}
			if tc.deferGroup {
				b.build(running[tc.active:], 512, tc.budget, tc.chunk, true, true, 2048)
				if len(b.prefill) != 4 {
					t.Fatalf("prefilled %d prompts after drain", len(b.prefill))
				}
				for i := range b.prefill {
					if len(b.groups[i]) != tc.length-1 {
						t.Fatalf("prefix %d has %d rows", i, len(b.groups[i]))
					}
				}
			}
		})
	}
}

func TestQwen3PromptWindow(t *testing.T) {
	for _, tc := range []struct {
		name                           string
		length, queued, budget, cached int
		want                           time.Duration
	}{
		{"idle", 4, 1, 128, 0, 0},
		{"pair", 4, 2, 128, 0, 500 * time.Microsecond},
		{"burst", 8, 3, 128, 0, 3 * time.Millisecond},
		{"partial", 8, 3, 128, 3, 3 * time.Millisecond},
		{"suffix", 40, 3, 32, 32, 3 * time.Millisecond},
		{"suffix-budget", 40, 3, 31, 32, 0},
		{"suffix-long", 41, 3, 128, 32, 0},
		{"suffix-disabled", 40, 3, 128, 32, 0},
		{"long-exact", 33, 3, 4, 32, 3 * time.Millisecond},
		{"exact", 8, 3, 128, 7, 3 * time.Millisecond},
		{"full", 8, 16, 128, 0, 0},
		{"budget", 8, 3, 31, 0, 0},
		{"limit", 12, 3, 512, 0, 3 * time.Millisecond},
		{"over", 13, 3, 512, 0, 0},
		{"q8", 8, 3, 512, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{
					model: &Decoder{d: 4096}, shortPrefillTile: 64,
					slots: make([]*metalBatchSequence, 32), prefixes: make([]metalSlotPrefix, 32),
					paged: &metalPagedKV{layout: metalKVLayout{q8: tc.name == "q8"}, pages: [][]uint32{{0}}, refs: []int32{1}, pageCache: make([]*metalCachedPage, 1)},
				}
				start := time.Now()
				s := &BatchScheduler{dec: d, waiting: make([]*scheduledBatchRequest, tc.queued), cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: tc.budget}}
				d.prefixes[0].live = make([]int, tc.cached)
				s.waiting[0] = &scheduledBatchRequest{ctx: t.Context(), history: make([]int, tc.length), promptLen: tc.length, reusePrompt: tc.name != "suffix-disabled", submitted: start}
				s.mu.Lock()
				s.waitForPromptPeers(start.Add(-time.Second), false)
				s.mu.Unlock()
				if got := time.Since(start); got != tc.want {
					t.Fatalf("waited %v, want %v", got, tc.want)
				}
			})
		})
	}
}

func TestQwen3PromptScoring(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		clients, length, budget int
		want                    bool
	}{
		{"full", 16, 8, 128, true},
		{"8B", 8, 6, 128, false},
		{"budget", 16, 8, 127, false},
		{"too-many", 17, 4, 128, false},
		{"limit", 16, 12, 192, true},
		{"long", 4, 13, 128, false},
		{"chunk", 4, 8, 128, false},
		{"suffix", 4, 40, 32, true},
		{"suffix-long", 4, 41, 128, false},
		{"suffix-budget", 4, 40, 31, false},
		{"suffix-8B", 4, 40, 32, false},
		{"shared", 4, 8, 128, false},
		{"blocked", 4, 8, 128, false},
		{"scores", 4, 8, 128, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := Decoder{d: 2560}
			if tc.name == "8B" || tc.name == "suffix-8B" {
				model.d = 4096
			}
			step := batchIteration{mixed: &batchedMetalDecoder{model: &model, shortPrefillTile: 64, paged: &metalPagedKV{}}}
			running := make([]*scheduledBatchRequest, tc.clients)
			for i := range running {
				running[i] = &scheduledBatchRequest{
					history: make([]int, tc.length), promptLen: tc.length, end: tc.length + 8,
					stream: &BatchStream{tokens: make(chan BatchToken, 1)}, reusePrompt: true, logprobs: -1,
				}
			}
			switch tc.name {
			case "suffix", "suffix-long", "suffix-budget", "suffix-8B":
				for _, r := range running {
					r.pos = 32
					r.stream.cached.Store(32)
				}
			case "chunk":
				running[1].pos = 1
			case "shared":
				running[1].queuedPrefix = 3
			case "blocked":
				running[1].stream.tokens <- BatchToken{}
			case "scores":
				running[1].logprobs = 3
			}
			if got := step.canSampleTogether(running, tc.budget, 512); got != tc.want {
				t.Fatalf("joint scoring %v, want %v", got, tc.want)
			}
		})
	}
}

func TestDenseSharedPageWindow(t *testing.T) {
	for _, tc := range []struct {
		name           string
		length, budget int
		previous       bool
		keys           []int
		want           time.Duration
	}{
		{"independent", 56, 256, false, []int{1, 2, 3}, 0},
		{"previous", 56, 256, true, []int{1}, 500 * time.Microsecond},
		{"no-repeat", 56, 256, true, []int{1, 2, 3}, 500 * time.Microsecond},
		{"pair", 56, 256, false, []int{1, 1}, 500 * time.Microsecond},
		{"interleaved", 56, 256, false, []int{1, 2, 1}, 3 * time.Millisecond},
		{"small", 40, 256, true, []int{1, 2, 1}, 0},
		{"large", 129, 512, true, []int{1, 2, 1}, 0},
		{"budget", 56, 111, true, []int{1, 2, 1}, 0},
		{"phi", 56, 256, false, []int{1, 2, 1}, 3 * time.Millisecond},
		{"unmeasured", 56, 256, true, []int{1, 2, 1}, 0},
		{"full", 56, 256, true, []int{1, 2, 1, 2, 1, 2, 1, 2}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{model: &Decoder{d: 4096}, shortPrefillTile: 64, firstPageRows: 17,
					slots: make([]*metalBatchSequence, 16), paged: &metalPagedKV{}}
				switch tc.name {
				case "phi":
					d.model.d, d.shortPrefillTile, d.firstPageRows = 3072, 0, 31
				case "unmeasured":
					d.firstPageRows = 0
				}
				s := &BatchScheduler{dec: d, cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: tc.budget}}
				start := time.Now()
				for _, key := range tc.keys {
					tokens := make([]int, tc.length)
					tokens[0] = key
					s.waiting = append(s.waiting, &scheduledBatchRequest{ctx: t.Context(), history: tokens, promptLen: tc.length, reusePrompt: true, submitted: start})
				}
				s.mu.Lock()
				s.waitForPromptPeers(start, tc.previous)
				s.mu.Unlock()
				if got := time.Since(start); got != tc.want {
					t.Fatalf("waited %v, want %v", got, tc.want)
				}
			})
		})
	}
}

func TestDenseCachedPageWindow(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		header, rows, budget int
		previous, match      bool
		want                 time.Duration
	}{
		{"header only", 64, 56, 256, false, false, 0},
		{"prior sharing", 64, 56, 256, true, false, 500 * time.Microsecond},
		{"new shared page", 128, 56, 112, false, true, 3 * time.Millisecond},
		{"over budget", 128, 56, 111, false, true, 0},
		{"short", 64, 40, 256, false, true, 0},
		{"long", 64, 129, 512, false, true, 0},
		{"tile", 384, 128, 512, false, true, 3 * time.Millisecond},
		{"past tile", 416, 97, 512, false, true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{model: &Decoder{d: 3072}, firstPageRows: 31,
					slots: make([]*metalBatchSequence, 16), prefixes: make([]metalSlotPrefix, 16), paged: &metalPagedKV{}}
				d.prefixes[0].live = make([]int, tc.header)
				s := &BatchScheduler{dec: d, cfg: BatchSchedulerConfig{TokenBudget: 512, PrefillBatch: tc.budget}}
				start := time.Now()
				for i := range 3 {
					ids := make([]int, tc.header+tc.rows)
					ids[tc.header] = i + 1
					if i == 2 && tc.match {
						ids[tc.header] = 1
					}
					s.waiting = append(s.waiting, &scheduledBatchRequest{ctx: t.Context(), history: ids, promptLen: len(ids), reusePrompt: true, submitted: start})
				}
				s.mu.Lock()
				s.waitForPromptPeers(start, tc.previous)
				s.mu.Unlock()
				if got := time.Since(start); got != tc.want {
					t.Fatalf("waited %v, want %v", got, tc.want)
				}
			})
		})
	}
}

func TestMappedDensePromptPeersPlan(t *testing.T) {
	for _, tc := range []struct {
		name        string
		lengths     []int
		pos, budget int
		want        bool
	}{
		{"pair", []int{3, 4}, 0, 7, true},
		{"cached", []int{4, 5, 8, 12}, 128, 29, true},
		{"short extension", []int{3, 5, 8, 12}, 128, 28, true},
		{"full", []int{12, 12, 12, 12}, 0, 48, true},
		{"budget", []int{4, 5, 8, 12}, 128, 28, false},
		{"large group", []int{3, 3, 3, 3, 3}, 0, 48, false},
		{"long", []int{4, 13}, 0, 48, false},
		{"short", []int{4, 2}, 0, 48, false},
		{"chunk", []int{4, 4}, 128, 48, false},
		{"draft", []int{4, 4}, 0, 48, false},
		{"blocked", []int{4, 4}, 0, 48, false},
		{"shared", []int{4, 4}, 0, 48, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{}, denseSampleRows: 64, paged: &metalPagedKV{}}
			step := batchIteration{mixed: d}
			var running []*scheduledBatchRequest
			for _, rows := range tc.lengths {
				n := tc.pos + rows
				r := &scheduledBatchRequest{
					history: make([]int, n), promptLen: n, pos: tc.pos, end: n + 4,
					stream: &BatchStream{tokens: make(chan BatchToken, 1)}, reusePrompt: true, logprobs: -1,
				}
				r.stream.cached.Store(int64(tc.pos))
				running = append(running, r)
			}
			switch tc.name {
			case "chunk":
				running[1].stream.cached.Store(0)
			case "draft":
				running[1].drafts = true
			case "blocked":
				running[1].stream.tokens <- BatchToken{}
			case "shared":
				running[1].queuedPrefix = 3
			}
			step.build(running, tc.budget, tc.budget, 32, true, true, 512)
			if step.sampleBatch != tc.want {
				t.Fatalf("joint scoring %t, want %t", step.sampleBatch, tc.want)
			}
			if tc.want {
				for i, n := range tc.lengths {
					if len(step.groups[i]) != n {
						t.Errorf("client %d got %d rows, want %d", i, len(step.groups[i]), n)
					}
				}
			}
		})
	}
}

func TestLiveDensePromptPlan(t *testing.T) {
	for _, tc := range []struct {
		name        string
		rows, chunk int
		want        bool
	}{
		{"small", 3, 32, true}, {"full", 7, 7, true}, {"reversed", 6, 32, true},
		{"over", 8, 32, false}, {"short", 2, 32, false}, {"budget", 7, 6, false},
		{"draft", 5, 32, false}, {"unpublished", 5, 32, false}, {"resident", 5, 32, false},
		{"second stream", 5, 32, false}, {"second prompt", 5, 32, false},
		{"split", 5, 32, false}, {"pending", 5, 32, false}, {"other model", 5, 32, false},
		{"mlx minimum", 2, 32, true}, {"mlx full", 7, 32, true}, {"mlx over", 8, 32, false},
		{"mlx split", 5, 32, false}, {"mlx no replay", 5, 32, false}, {"mlx budget", 6, 5, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{}, denseSampleRows: 64, paged: &metalPagedKV{}}
			step := batchIteration{mixed: d}
			request := func(n int) *scheduledBatchRequest {
				return &scheduledBatchRequest{
					history: make([]int, n), promptLen: n, end: n + 4, reusePrompt: true, logprobs: -1,
					stream: &BatchStream{tokens: make(chan BatchToken, 1)},
				}
			}
			active := request(9)
			active.promptLen, active.pos, active.lastToken, active.promptRemembered = 8, 8, time.Now(), true
			active.history[8] = 42
			prompt := request(32 + tc.rows)
			prompt.pos = 32
			prompt.stream.cached.Store(32)
			running := []*scheduledBatchRequest{active, prompt}
			if strings.HasPrefix(tc.name, "mlx ") {
				d.denseSampleRows, d.mlx4PromptPeers, d.sampleRowLimit = 0, true, 64
				d.model.qwen35 = &qwen35Decoder{taps: 4, prefillRows: 512}
				step.checkpointSpacing = qwenPromptCheckpointTokens
			}
			switch tc.name {
			case "mlx split":
				prompt.stream.cached.Store(0)
			case "mlx no replay":
				step.checkpointLimit = -1
			case "reversed":
				running[0], running[1] = prompt, active
			case "draft":
				active.drafts = true
			case "unpublished":
				active.promptRemembered = false
			case "resident":
				active.resident = &metalBatchLogits{}
			case "second stream":
				extra := *active
				running = append(running, &extra)
			case "second prompt":
				running = append(running, request(5))
			case "split":
				prompt.stream.cached.Store(0)
			case "pending":
				active.lastToken = time.Time{}
			case "other model":
				d.denseSampleRows = 0
			}
			step.build(running, 128, 128, tc.chunk, true, true, 512)
			if step.sampleBatch != tc.want {
				t.Fatalf("joint scoring %t, want %t", step.sampleBatch, tc.want)
			}
			if tc.want && (len(step.seqs) != 2 || step.ready[0] != active || step.prefill[0] != prompt ||
				len(step.groups[0]) != 1 || step.groups[0][0] != 42 || len(step.groups[1]) != tc.rows) {
				t.Fatalf("unexpected live and prompt groups %v", step.groups)
			}
		})
	}
}

func TestDenseThroughputWindow(t *testing.T) {
	const initial = 500 * time.Microsecond
	const burst = 3 * time.Millisecond
	for _, tc := range []struct {
		name                                  string
		length, queued, slots, budget, cached int
		want                                  time.Duration
	}{
		{"idle", 65, 1, 8, 512, 0, initial},
		{"recent pair", 96, 2, 8, 512, 0, initial},
		{"first pass full", 96, 5, 8, 512, 0, burst},
		{"sampling separate", 65, 15, 16, 512, 0, burst},
		{"two passes full", 66, 15, 16, 512, 0, 0},
		{"last length", 128, 7, 16, 512, 0, burst},
		{"at capacity", 128, 8, 16, 512, 0, 0},
		{"short", 64, 1, 16, 512, 0, 0},
		{"long", 129, 1, 16, 512, 0, 0},
		{"small pool", 96, 1, 7, 512, 0, 0},
		{"small budget", 96, 1, 8, 511, 0, 0},
		{"warm", 96, 1, 8, 512, 32, 0},
		{"warm first pass", 96, 5, 8, 512, 32, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{
					model: &Decoder{d: 4096, qwen35: &qwen35Decoder{prefillRows: 512}},
					slots: make([]*metalBatchSequence, tc.slots), prefixes: make([]metalSlotPrefix, tc.slots),
					sampleRowLimit: 64, mlx4PromptPeers: true,
				}
				d.prefixes[0].live = make([]int, tc.cached)
				s := &BatchScheduler{dec: d, waiting: make([]*scheduledBatchRequest, tc.queued),
					cfg: BatchSchedulerConfig{TokenBudget: tc.budget, PrefillBatch: 512, PreferPrefillThroughput: true}}
				start := time.Now()
				s.waiting[0] = &scheduledBatchRequest{ctx: t.Context(), history: make([]int, tc.length), promptLen: tc.length, submitted: start, reusePrompt: true}
				s.mu.Lock()
				s.waitForPromptPeers(start.Add(-time.Second), false)
				s.mu.Unlock()
				if got := time.Since(start); got != tc.want {
					t.Fatalf("waited %v, want %v", got, tc.want)
				}
			})
		})
	}
}

// A one-token reply can finish before the next admission. The remaining
// clients must then enter together instead of taking turns as leader.
func TestColdBurstAdmission(t *testing.T) {
	for _, tc := range []struct {
		name            string
		length, outputs int
		want            bool
	}{
		{"first", 65, 1, true}, {"longest", 128, 8, true}, {"short", 64, 8, false},
		{"over", 129, 8, false}, {"long reply", 96, 9, false}, {"default", 96, 8, false},
		{"throughput", 96, 8, false}, {"other layout", 96, 8, false}, {"deferred", 96, 8, false},
		{"small budget", 96, 8, false}, {"cached", 96, 8, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{d: 4096, qwen35: &qwen35Decoder{}},
				slots: make([]*metalBatchSequence, 8), mlx4PromptPeers: tc.name != "other layout", sampleRowLimit: 64}
			s := &BatchScheduler{dec: d, ctxSize: 2048, cfg: BatchSchedulerConfig{
				TokenBudget: 512, PrefillBatch: 512, PreferFirstResponse: tc.name != "default", PreferPrefillThroughput: tc.name == "throughput"}}
			if tc.name == "small budget" {
				s.cfg.PrefillBatch = 256
			}
			if tc.name == "cached" {
				d.prefixes = make([]metalSlotPrefix, 8)
				d.prefixes[0].live = make([]int, 32)
			}
			for range 8 {
				r := &scheduledBatchRequest{ctx: t.Context(), history: make([]int, tc.length), promptLen: tc.length, end: tc.length + tc.outputs,
					stream: &BatchStream{tokens: make(chan BatchToken, 1)}, submitted: time.Now(), reusePrompt: tc.name == "cached"}
				if tc.name == "deferred" {
					r.deferredTokens = 1
				}
				s.waiting = append(s.waiting, r)
			}
			step := &batchIteration{mixed: d}
			group := s.admit(step, nil)
			if !tc.want {
				if len(group) != 8 || group[0].burstLeader {
					t.Fatalf("expected ordinary admission, got %d", len(group))
				}
				return
			}
			if len(group) != 1 || !group[0].burstLeader {
				t.Fatalf("expected one leader, got %d", len(group))
			}
			if tc.outputs == 1 {
				group[0].seq.Release()
				group = s.admit(step, nil)
				if len(group) != 7 || group[0].burstLeader {
					t.Fatalf("serialized remaining clients: %d", len(group))
				}
				return
			}
			leader := group[0]
			leader.pos = tc.length - 1
			group = s.admit(step, group)
			if len(group) != 8 {
				t.Fatalf("only reserved %d clients", len(group))
			}
			step.build(group, 512, 512, 32, true, true, 2048)
			if len(step.ready) != 1 || len(step.prefill) != 0 {
				t.Fatal("split the waiting prefixes during a short reply")
			}
			step.build(group[1:], 512, 512, 32, true, true, 2048)
			if len(step.prefill) != 7 {
				t.Fatalf("started %d waiting prefixes", len(step.prefill))
			}
			rows := 0
			for _, g := range step.groups {
				rows += len(g)
			}
			if rows != 512 {
				t.Fatalf("issued %d rows", rows)
			}
		})
	}
}

// A burst with two full passes should produce several complete prompts
// before the second pass. The last row of each prompt still needs scoring.
func TestFirstResponseColdGroups(t *testing.T) {
	for _, tc := range []struct {
		name                          string
		count, length, outputs, first int
	}{
		{"mapped", 7, 96, 2, 4}, {"mapped over", 7, 112, 2, 0},
		{"odd", 7, 96, 2, 4}, {"even", 8, 96, 2, 4}, {"full", 15, 65, 1, 8},
		{"one tile", 8, 65, 2, 0}, {"small tail", 7, 80, 2, 0}, {"over", 15, 66, 2, 0},
		{"long replies", 7, 96, 3, 0}, {"no leader", 7, 96, 2, 0},
		{"cached", 7, 96, 2, 0}, {"blocked", 7, 96, 2, 0}, {"fork", 7, 96, 2, 0},
		{"checkpoint", 7, 96, 2, 0}, {"mixed", 7, 96, 2, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{d: 4096, qwen35: &qwen35Decoder{}}, paged: &metalPagedKV{}, mlx4PromptPeers: true}
			if strings.HasPrefix(tc.name, "mapped") {
				d.model.d, d.shortPrefillTile, d.sampleRowLimit, d.mlx4PromptPeers = 2048, 64, 64, false
			}
			step := batchIteration{mixed: d, ready: []*scheduledBatchRequest{{burstLeader: tc.name != "no leader"}}}
			running := make([]*scheduledBatchRequest, tc.count)
			for i := range running {
				n := tc.length
				if tc.name == "mixed" {
					n += i
				}
				running[i] = &scheduledBatchRequest{stream: &BatchStream{tokens: make(chan BatchToken, 1)}, history: make([]int, n), promptLen: n, end: n + tc.outputs}
			}
			last := running[tc.count-1]
			switch tc.name {
			case "cached":
				last.pos = 1
			case "blocked":
				last.stream.tokens <- BatchToken{}
			case "fork":
				step.prefillWait = make([]bool, tc.count)
				step.prefillWait[tc.count-1] = true
			case "checkpoint":
				step.checkpointSpacing = 512
				last.reusePrompt = true
				last.queuedPrefix = 32
			}
			build := func(group []*scheduledBatchRequest) {
				step.build(group, 512, 512, 32, true, true, 2048)
				rows := 0
				for _, g := range step.groups[:len(step.seqs)] {
					rows += len(g)
				}
				if rows > 512 {
					t.Fatalf("issued %d rows", rows)
				}
			}
			build(running)
			if tc.first == 0 {
				for _, r := range running {
					if r.shortGroup {
						t.Fatal("unexpected split")
					}
				}
				return
			}
			if len(step.prefill) != tc.first {
				t.Fatalf("prefilled %d, want %d", len(step.prefill), tc.first)
			}
			for i, r := range step.prefill {
				if r != running[i] || !r.shortGroup || len(step.groups[i]) != r.promptLen-1 {
					t.Fatalf("incomplete or reordered prefix %d", i)
				}
				r.pos = r.promptLen - 1
			}
			for range tc.outputs {
				build(running)
				if len(step.ready) != tc.first || len(step.prefill) != 0 {
					t.Fatal("mixed the second group into scoring")
				}
				for _, r := range step.ready {
					r.pos++
					r.history = append(r.history, 1)
				}
			}
			build(running[tc.first:])
			if len(step.prefill) != tc.count-tc.first {
				t.Fatal("lost waiting group")
			}
			for i, r := range step.prefill {
				if r.shortGroup || len(step.groups[i]) != r.promptLen-1 {
					t.Fatal("split remaining prefix")
				}
			}
		})
	}
}

func TestMappedBurstProfiles(t *testing.T) {
	for _, tc := range []struct {
		name                        string
		width, tile, sample, length int
		enabled                     bool
	}{
		{"2B", 2048, 64, 64, 96, true},
		{"2B over", 2048, 64, 64, 97, false},
		{"2B replay control", 2048, 64, 64, 112, false},
		{"9B", 4096, 64, 64, 96, true},
		{"9B over", 4096, 64, 64, 97, false},
		{"9B control", 4096, 64, 64, 112, false},
		{"4B", 2560, 64, 64, 96, false},
		{"IQ4_XS", 4096, 0, 64, 96, false},
		{"no scoring policy", 4096, 64, 0, 96, false},
		{"short", 2048, 64, 64, 64, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{model: &Decoder{d: tc.width, qwen35: &qwen35Decoder{}},
					slots: make([]*metalBatchSequence, 8), shortPrefillTile: tc.tile, sampleRowLimit: tc.sample}
				start := time.Now()
				r := &scheduledBatchRequest{ctx: t.Context(), history: make([]int, tc.length), promptLen: tc.length, end: tc.length + 8, submitted: start}
				s := &BatchScheduler{dec: d, waiting: []*scheduledBatchRequest{r}, cfg: BatchSchedulerConfig{
					TokenBudget: 512, PrefillBatch: 512, PreferFirstResponse: true}}
				if got := s.startColdBurst(r, time.Time{}); got != tc.enabled {
					t.Fatalf("first response enabled = %t", got)
				}
				s.cfg.PreferFirstResponse = false
				s.cfg.PreferPrefillThroughput = true
				s.mu.Lock()
				s.waitForPromptPeers(start.Add(-time.Second), false)
				s.mu.Unlock()
				if got := time.Since(start); got != 0 {
					t.Fatalf("changed the throughput window by %v", got)
				}
			})
		})
	}
}

func TestShortBeforeLong(t *testing.T) {
	request := func(n int) *scheduledBatchRequest {
		return &scheduledBatchRequest{
			submitted: time.Now(), history: make([]int, n), promptLen: n, end: n + 8,
			stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
	}
	decoder := func() *batchedMetalDecoder {
		return &batchedMetalDecoder{model: &Decoder{d: 2048, qwen35: &qwen35Decoder{}},
			paged: &metalPagedKV{}, sampleRowLimit: 64, shortPrefillTile: 64}
	}
	for _, name := range []string{"mapped", "mlx4", "cancelled", "blocked after prefill"} {
		t.Run(name, func(t *testing.T) {
			d := decoder()
			if name == "mlx4" {
				d.shortPrefillTile, d.model.d, d.mlx4PromptPeers = 0, 4096, true
			}
			b := batchIteration{mixed: d, nextPrefill: 2}
			long, a, c := request(384), request(65), request(33)
			running := []*scheduledBatchRequest{long, a, c}
			b.build(running, 512, 512, 256, true, true, 4096)
			if len(b.prefill) != 2 || b.prefill[0] != a || b.prefill[1] != c || len(b.groups[0]) != 64 || len(b.groups[1]) != 32 {
				t.Fatal("short prefixes did not reach their sampling rows together")
			}
			a.pos, c.pos = 64, 32
			switch name {
			case "cancelled":
				running = []*scheduledBatchRequest{long, request(33), request(48)}
			case "blocked after prefill":
				a.stream.tokens <- BatchToken{}
				c.stream.tokens <- BatchToken{}
			}
			b.build(running, 512, 512, 256, true, true, 4096)
			for i, r := range b.prefill {
				if r == long {
					rows := len(b.groups[len(b.ready)+i])
					if rows == 0 || len(b.ready) > 0 && rows > 32 {
						t.Fatalf("long prefix got %d rows", rows)
					}
					if len(b.ready) > 0 {
						long.pos += rows
						b.build(running, 512, 512, 256, true, true, 4096)
						if len(b.prefill) != 1 || len(b.groups[len(b.ready)]) != 256 {
							t.Fatal("did not resume calibrated budget")
						}
					}
					return
				}
			}
			t.Fatal("long request deferred twice")
		})
	}
	for _, name := range []string{"medium", "too many rows", "long answer", "cached", "partial", "blocked", "fork", "queued", "checkpoint", "unsupported layout", "no mixing", "small budget", "same age", "mlx4 page"} {
		t.Run(name, func(t *testing.T) {
			d := decoder()
			b := batchIteration{mixed: d}
			long, short := request(512), request(33)
			running := []*scheduledBatchRequest{long, short}
			budget := 512
			var prev time.Time
			switch name {
			case "medium":
				running[0] = request(383)
			case "too many rows":
				running = append(running, request(65), request(65), request(65), request(65))
			case "long answer":
				short.end++
			case "cached":
				short.pos = 1
			case "partial":
				long.pos = 1
			case "blocked":
				long.stream.tokens <- BatchToken{}
			case "fork":
				b.prefillWait = []bool{false, true}
			case "queued":
				long.queuedPrefix = 32
			case "checkpoint":
				b.prefillEnd = []int{32, 0}
			case "unsupported layout":
				d.shortPrefillTile = 0
			case "no mixing":
				b.deferPrompts = true
			case "small budget":
				budget--
			case "same age":
				prev = long.submitted
			case "mlx4 page":
				d.mlx4PromptPeers = true
				running[1] = request(32)
			}
			if b.shortBeforeLong(running, budget, 4096, prev) {
				t.Fatal("unexpected short pass")
			}
		})
	}
}

func TestLongBurstWindow(t *testing.T) {
	const initial = 500 * time.Microsecond
	for _, tc := range []struct {
		name           string
		length, queued int
		wait           time.Duration
	}{
		{"recent", 384, 1, initial}, {"idle", 512, 1, 0}, {"confirmed", 512, 2, initial}, {"long only", 512, 2, 0},
		{"full", 512, 4, 0}, {"cached", 512, 1, 0}, {"below", 383, 2, 0},
		{"above", 1025, 2, 0}, {"long reply", 512, 2, 0}, {"no mixing", 512, 2, 0},
		{"partial", 512, 2, 0}, {"other layout", 512, 2, 0}, {"old", 512, 2, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				d := &batchedMetalDecoder{model: &Decoder{d: 4096, qwen35: &qwen35Decoder{}},
					slots: make([]*metalBatchSequence, 8), prefixes: make([]metalSlotPrefix, 8),
					sampleRowLimit: 64, mlx4PromptPeers: tc.name != "other layout"}
				s := BatchScheduler{dec: d, sawShortPrompt: tc.name != "long only", waiting: make([]*scheduledBatchRequest, tc.queued), cfg: BatchSchedulerConfig{
					TokenBudget: 512, PrefillBatch: 512, DisableContinuousBatching: tc.name == "no mixing"}}
				start := time.Now()
				last := start
				r := &scheduledBatchRequest{ctx: t.Context(), history: make([]int, tc.length), promptLen: tc.length, end: tc.length + 8, submitted: start, reusePrompt: true}
				s.waiting[0] = r
				switch tc.name {
				case "idle":
					last = start.Add(-time.Second)
				case "cached":
					d.prefixes[0].live = make([]int, 32)
				case "long reply":
					r.end++
				case "partial":
					r.pos = 1
				case "old":
					r.submitted = start.Add(-initial)
				}
				s.mu.Lock()
				s.waitForPromptPeers(last, false)
				s.mu.Unlock()
				if got := time.Since(start); got != tc.wait {
					t.Fatalf("waited %v, want %v", got, tc.wait)
				}
			})
		})
	}
}
