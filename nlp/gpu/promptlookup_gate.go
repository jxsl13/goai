package gpu

import "time"

// Recurrent speculation must pay for its verification, and rejected windows
// pay for restore and replay. A paused gate checks copies against tokens the
// decoder was already going to sample, with no speculative device work.
type promptLookupGate struct {
	index     *ngramIndex
	mod       *ngramMod
	shadow    []int
	confirmed int
	minimum   int
	armed     bool
	probeAt   int
	failures  int
	ordinary  time.Duration
	recent    [4]time.Duration
	windows   int
	savings   time.Duration
}

func (g *promptLookupGate) needsLookup(generated int) bool {
	return g.armed || generated >= g.probeAt &&
		(len(g.shadow) == 0 || g.confirmed >= g.required() && len(g.shadow) < 2)
}

func (g *promptLookupGate) required() int { return max(2, g.minimum) + min(g.failures, 2) }

func (g *promptLookupGate) draft(guesses []int, generated int) []int {
	if g.armed {
		return guesses
	}
	if generated < g.probeAt {
		return nil
	}
	if g.confirmed >= g.required() {
		if len(g.shadow) >= 2 {
			return g.shadow
		}
		if len(guesses) >= 2 {
			return guesses
		}
	}
	if len(g.shadow) == 0 && len(guesses) >= 2 {
		g.shadow = guesses
		g.confirmed = 0
	}
	return nil
}

func (g *promptLookupGate) observePlain(token int, elapsed time.Duration) {
	if g.ordinary == 0 {
		g.ordinary = elapsed
	} else {
		g.ordinary = (3*g.ordinary + elapsed) / 4
	}
	g.confirmPlain(token)
}

func (g *promptLookupGate) confirmPlain(token int) {
	if len(g.shadow) > 0 && g.shadow[0] == token {
		g.shadow = g.shadow[1:]
		g.confirmed++
	} else {
		g.shadow = nil
		g.confirmed = 0
	}
}

func (g *promptLookupGate) observeDraft(generated, emitted int, elapsed time.Duration) {
	g.shadow = nil
	g.confirmed = 0
	gain := g.ordinary*time.Duration(emitted) - elapsed
	slot := g.windows % len(g.recent)
	g.savings += gain - g.recent[slot]
	g.recent[slot] = gain
	g.windows++
	g.armed = g.savings > 0
	if g.armed {
		return
	}
	g.probeAt = generated + (8 << min(g.failures, 2))
	g.failures++
	g.recent = [4]time.Duration{}
	g.windows = 0
	g.savings = 0
}
