package gpu

import (
	"slices"
	"testing"
	"time"
)

func TestMTPRowsFillWeightReads(t *testing.T) {
	for streams, want := range map[int]int{1: 4, 2: 8, 3: 8, 4: 8, 5: 16, 8: 16, 9: 24, 24: 48, 40: 48} {
		if got := mtpRows(streams); got != want {
			t.Errorf("%d streams: %d rows, want %d", streams, got, want)
		}
	}
}

func TestMTPAcceptanceByPosition(t *testing.T) {
	var a mtpAcceptance
	a.observe(3, 1) // the third draft was never tested
	a.observe(1, 0)
	a.observe(0, 0)
	want := [maxMTPDepth][2]float64{{1, 2}, {0, 1}, {0, 0}}
	for i, p := range a {
		if p.hits != want[i][0] || p.tries != want[i][1] {
			t.Fatalf("position %d: %v, want %v", i, p, want[i])
		}
	}
	if got := a.rate(2); got != .6 {
		t.Fatalf("an untested position has rate %v", got)
	}
	// Text that changes must show within a few dozen cycles.
	for range 1000 {
		a.observe(1, 1)
	}
	if got := a.rate(0); got < .97 {
		t.Fatalf("rate %v after a long accepted run", got)
	}
	for range 2 * mtpRecentTries {
		a.observe(1, 0)
	}
	if got := a.rate(0); got > .3 {
		t.Fatalf("rate %v after the text changed", got)
	}
}

func mtpRequests(rates ...float64) (out []*scheduledBatchRequest) {
	for _, rate := range rates {
		r := new(scheduledBatchRequest)
		for i := range r.mtpAccepted {
			r.mtpAccepted[i].hits, r.mtpAccepted[i].tries = 1e6*rate, 1e6
		}
		out = append(out, r)
	}
	return out
}

func TestMTPDepthFollowsCostAndAcceptance(t *testing.T) {
	const ms = time.Millisecond
	// One stream on Qwen3.5-4B.
	costs := [maxMTPDepth]time.Duration{32 * ms, 35 * ms, 39 * ms}
	for _, tc := range []struct {
		name  string
		rate  float64
		cycle [maxMTPDepth]time.Duration
		limit int
		want  int
	}{
		{"all accepted", 1, costs, 3, 3},
		// The third draft adds 0.22 to 1.96 tokens, but 11% to the time.
		{"often rejected", .6, costs, 3, 2},
		{"mostly rejected", .2, costs, 3, 1},
		{"costly rows", 1, [maxMTPDepth]time.Duration{32 * ms, 50 * ms, 70 * ms}, 3, 1},
		{"not measured", 1, [maxMTPDepth]time.Duration{32 * ms}, 3, 1},
		{"token limit", 1, costs, 2, 2},
	} {
		c := mtpDepthCosts{cycle: tc.cycle}
		depths := []int{1}
		c.deepen(mtpRequests(tc.rate), depths, []int{tc.limit}, 7)
		if depths[0] != tc.want {
			t.Errorf("%s: depth %d, want %d", tc.name, depths[0], tc.want)
		}
	}
}

func TestMTPDepthSharesRoom(t *testing.T) {
	c := mtpDepthCosts{cycle: [maxMTPDepth]time.Duration{1000, 1001, 1002}}
	ready := mtpRequests(.9, .9, .9, .9)
	var drafts [4]int
	for range 40 {
		depths := []int{1, 1, 1, 0} // the last one does not draft
		c.deepen(ready, depths, []int{3, 3, 3, 0}, 2)
		if depths[3] != 0 {
			t.Fatal("deepened a stream without a draft")
		}
		for i, d := range depths {
			drafts[i] += d
		}
	}
	if total := drafts[0] + drafts[1] + drafts[2]; total != 40*5 {
		t.Fatalf("%d drafts in 40 cycles with room for 5", total)
	}
	if lo, hi := slices.Min(drafts[:3]), slices.Max(drafts[:3]); hi-lo > 20 {
		t.Fatalf("drafts per stream %v", drafts[:3])
	}
	depths := []int{1, 1, 1, 1}
	if c.deepen(ready, depths, []int{3, 3, 3, 3}, 0); slices.Max(depths) != 1 {
		t.Fatalf("depths %v without room", depths)
	}
}

// After each ordinary step, every depth runs once, also one that lost before.
func TestMTPDepthTriesAllAfterPlainStep(t *testing.T) {
	var g mtpGate
	ready := mtpRequests(1)
	cycle := func(cost [maxMTPDepth]time.Duration) int {
		depths := []int{1}
		g.depths.deepen(ready, depths, []int{maxMTPDepth}, 7)
		g.depths.observe(depths[0], cost[depths[0]-1])
		return depths[0]
	}
	deepLoses := [maxMTPDepth]time.Duration{30, 60, 90}
	if d := cycle(deepLoses); d != 1 {
		t.Fatalf("depth %d before any measurement", d)
	}
	run := func(kv int, cost [maxMTPDepth]time.Duration, want ...int) {
		t.Helper()
		g.observePlain(kv, 20)
		var got []int
		for range want {
			got = append(got, cycle(cost))
		}
		if !slices.Equal(got, want) {
			t.Fatalf("depths %v, want %v", got, want)
		}
	}
	run(0, deepLoses, 1, 2, 3, 1, 1)
	// The context moved, so the earlier costs must not count.
	run(10*mtpPlainContext, [maxMTPDepth]time.Duration{30, 31, 32}, 1, 2, 3, 3, 3)
	if g.depths.cycle != [maxMTPDepth]time.Duration{30, 31, 32} {
		t.Fatalf("costs %v kept a share of the old context", g.depths.cycle)
	}
}
