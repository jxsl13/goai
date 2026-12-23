package gpu

import "time"

const (
	// A request stops drafting once it has lost this many ordinary steps.
	mtpLossSteps = 6
	// Every mtpPlainEvery-th cycle is an ordinary step, and so is the next one
	// after the cached tokens of a stream moved by mtpPlainContext. Both keep
	// the comparison current while the context changes.
	mtpPlainEvery   = 64
	mtpPlainContext = 512
	// Acceptance depends on the text, so one losing request says little about
	// the next. After this many in a row, new requests stop drafting too.
	mtpLosingRequests = 3
	// Drafting that survives this many cycles forgets earlier losses.
	mtpSettledCycles = 64
	// The first probe after a pause waits for this many generated tokens.
	// Each failed probe doubles the distance.
	mtpProbeTokens   = 2048
	mtpProbeDoubling = 5
)

// mtpGate decides for one number of active streams whether MTP pays. It
// compares each drafted cycle with the ordinary steps that would have
// produced the same tokens. A cumulative sum of the losses, never credited
// above zero, separates a slow drafter from a few rejected drafts.
type mtpGate struct {
	plain    time.Duration
	plainKV  int // cached tokens per stream when plain was measured
	balance  time.Duration
	depths   mtpDepthCosts
	cycles   int
	survived int // drafted cycles since the last loss
	losses   int // requests in a row that lost
	paused   bool
	probeAt  uint64
}

// needsPlain reports whether the next cycle should be an ordinary step, at kv
// cached tokens per stream. The first two cycles always draft.
func (g *mtpGate) needsPlain(kv int) bool {
	return g.cycles%mtpPlainEvery == 2 || g.plain != 0 && g.moved(kv)
}

func (g *mtpGate) moved(kv int) bool {
	return kv > g.plainKV+mtpPlainContext || kv < g.plainKV-mtpPlainContext
}

func (g *mtpGate) observePlain(kv int, elapsed time.Duration) {
	g.cycles++
	moved := g.moved(kv)
	g.depths.restart(moved)
	if g.plain == 0 || moved {
		g.plain, g.plainKV = elapsed, kv
	} else {
		g.plain = (g.plain + elapsed) / 2
	}
}

// observeDraft records a cycle that emitted tokens across rows streams. It
// reports whether the caller should stop drafting for a request. generated is
// the scheduler's token count.
func (g *mtpGate) observeDraft(rows, tokens int, elapsed time.Duration, generated uint64) bool {
	g.cycles++
	if g.plain == 0 {
		return false
	}
	g.balance = min(0, g.balance+g.plain*time.Duration(tokens)/time.Duration(rows)-elapsed)
	if g.balance > -mtpLossSteps*g.plain {
		if g.survived++; g.survived == mtpSettledCycles {
			g.losses = 0
		}
		return false
	}
	g.balance, g.survived = 0, 0
	if g.losses++; g.losses >= mtpLosingRequests {
		g.paused = true
		g.probeAt = generated + mtpProbeTokens<<min(g.losses-mtpLosingRequests, mtpProbeDoubling)
	}
	return true
}

// admits reports whether a new request should build a draft cache. A probe
// may have to evaluate a prompt again that ordinary requests had cached, so
// it also waits until that work is small next to the tokens generated since.
func (g *mtpGate) admits(prompt int, generated uint64) bool {
	if g.paused && (generated < g.probeAt || generated-g.probeAt < 8*uint64(prompt)) {
		return false
	}
	// Keep part of the balance, or a series of short replies would hide a
	// loss that none of them reaches alone.
	g.paused, g.balance = false, g.balance/2
	return true
}
