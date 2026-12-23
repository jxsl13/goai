package gpu

import (
	"math/rand/v2"
	"testing"
	"time"
)

// drive runs cycles of one stream until it loses. Each draft costs cycle and is accepted with probability accept.
func (g *mtpGate) drive(rng *rand.Rand, cycles int, plain, cycle time.Duration, accept float64) (tokens, lost int) {
	for i := range cycles {
		if g.needsPlain(tokens) {
			g.observePlain(tokens, plain)
			tokens++
			continue
		}
		n := 1
		if rng.Float64() < accept {
			n = 2
		}
		tokens += n
		if g.observeDraft(1, n, cycle, uint64(tokens)) {
			return tokens, i
		}
	}
	return tokens, -1
}

func TestMTPGateSeparatesLossFromNoise(t *testing.T) {
	const ms = time.Millisecond
	for seed := range uint64(200) {
		rng := rand.New(rand.NewPCG(seed, 1))
		// Qwen3.5-9B: a cycle costs 2.04 ordinary steps and emits 1.76 tokens.
		var slow mtpGate
		if tokens, lost := slow.drive(rng, 2000, 32*ms, 65*ms, .76); lost < 0 || tokens > 160 {
			t.Fatalf("seed %d: the slow drafter emitted %d tokens (lost at %d)", seed, tokens, lost)
		}
		// Qwen3.5-4B on code gains about 12% and rejects a tenth of its drafts.
		var fast mtpGate
		if _, lost := fast.drive(rng, 1000, 20*ms, 34*ms, .9); lost >= 0 {
			t.Errorf("seed %d: a profitable drafter stopped at cycle %d", seed, lost)
		}
	}
}

func TestMTPGatePausesAfterLosingRequests(t *testing.T) {
	var g mtpGate
	lose := func(generated uint64) {
		t.Helper()
		for range 100 {
			if g.needsPlain(0) {
				g.observePlain(0, time.Millisecond)
			} else if g.observeDraft(1, 1, 2*time.Millisecond, generated) {
				return
			}
		}
		t.Fatal("a drafter at half speed keeps drafting")
	}
	win := func(cycles int) {
		for range cycles {
			g.observeDraft(1, 2, time.Millisecond, 0)
		}
	}
	for i := range mtpLosingRequests - 1 {
		if lose(0); g.paused || !g.admits(1<<20, 0) {
			t.Fatalf("losing request %d stopped the following ones", i+1)
		}
	}
	// A profitable request in between starts the count again.
	win(mtpSettledCycles)
	for range mtpLosingRequests - 1 {
		if lose(0); g.paused {
			t.Fatal("a settled drafter kept its earlier losses")
		}
	}
	at := uint64(1000)
	for i, want := range []uint64{2048, 4096, 8192, 16384, 32768, 65536, 65536} {
		if lose(at); !g.paused || g.probeAt-at != want {
			t.Fatalf("pause %d: paused %v for %d tokens, want %d", i, g.paused, g.probeAt-at, want)
		}
		at = g.probeAt
		if g.admits(0, at-1) || g.admits(100, at+799) || !g.admits(100, at+800) {
			t.Fatalf("pause %d: the probe ignores the distance or the prompt", i)
		}
		at += 800
	}
	g = mtpGate{plain: time.Millisecond, balance: -3 * time.Millisecond}
	if g.admits(1, 0); g.balance != -1500*time.Microsecond {
		t.Fatalf("a new request starts with balance %v", g.balance)
	}
}

func TestMTPGateFollowsContextGrowth(t *testing.T) {
	var g mtpGate
	g.cycles = 2
	g.observePlain(100, 10*time.Millisecond)
	if g.needsPlain(612) || !g.needsPlain(613) {
		t.Fatal("the comparison ignores the context")
	}
	g.observePlain(5000, 30*time.Millisecond)
	if g.plain != 30*time.Millisecond || g.needsPlain(5000) || !g.needsPlain(100) {
		t.Fatalf("ordinary step %v after the context moved", g.plain)
	}
	// Four streams share one cycle: eight tokens replace two ordinary steps.
	if g.observeDraft(4, 8, 60*time.Millisecond, 0); g.balance != 0 {
		t.Fatalf("break-even cycle left a balance of %v", g.balance)
	}
	if g.observeDraft(4, 7, 60*time.Millisecond, 0); g.balance != -7500*time.Microsecond {
		t.Fatalf("balance %v after a lost token", g.balance)
	}
}
