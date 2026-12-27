package gpu

import "time"

const (
	// maxMTPDepth bounds the drafts of one slot in a cycle.
	maxMTPDepth = 3
	// The Metal matrix kernels take eight rows per weight read. A target pass
	// costs about the same up to that many rows, and then a step more.
	mtpRowTile = 8

	mtpPriorTries  = 4
	mtpRecentTries = 32
)

// mtpRows is the largest target pass of a cycle over streams slots. Every
// stream may draft once. Deeper drafts only fill the last weight read.
func mtpRows(streams int) int {
	filled := (2*streams + mtpRowTile - 1) / mtpRowTile * mtpRowTile
	return min(batchedLookupRows, filled, streams*(1+maxMTPDepth))
}

// mtpAcceptance counts, for each draft position of a request, how often the
// target accepted it after accepting the ones before.
type mtpAcceptance [maxMTPDepth]struct{ hits, tries float64 }

func (a *mtpAcceptance) observe(proposed, accepted int) {
	for i := range min(proposed, accepted+1) {
		p := &a[i]
		if p.tries == mtpRecentTries {
			p.hits, p.tries = p.hits/2, p.tries/2
		}
		p.tries++
		if i < accepted {
			p.hits++
		}
	}
}

// rate starts from what Qwen3.5-4B accepts on mixed text.
func (a *mtpAcceptance) rate(position int) float64 {
	prior := [maxMTPDepth]float64{.8, .65, .6}[position]
	p := a[position]
	return (p.hits + mtpPriorTries*prior) / (p.tries + mtpPriorTries)
}

// mtpDepthCosts holds the recent duration of a cycle by its deepest draft.
type mtpDepthCosts struct {
	cycle [maxMTPDepth]time.Duration
	// The next cycles try each depth in turn, so that all costs stem from
	// about the same context and a refused depth gets another chance.
	trial int
	turn  int // the stream that may go deeper first
}

// restart measures the depths again. The old costs are void if the context moved.
func (c *mtpDepthCosts) restart(moved bool) {
	if moved {
		c.cycle = [maxMTPDepth]time.Duration{}
	}
	c.trial = 1
}

func (c *mtpDepthCosts) observe(depth int, elapsed time.Duration) {
	if c.trial > 0 {
		if c.trial++; c.trial > maxMTPDepth {
			c.trial = 0
		}
	}
	if old := &c.cycle[depth-1]; *old == 0 {
		*old = elapsed
	} else {
		*old += (elapsed - *old) / 4
	}
}

// pays reports whether cycles that go one draft deeper than depth emit more
// tokens per second, given the expected tokens of a cycle and the gain.
func (c *mtpDepthCosts) pays(depth int, tokens, gain float64) bool {
	if c.trial > 0 {
		return depth < c.trial
	}
	shallow, deep := c.cycle[depth-1], c.cycle[depth]
	return shallow > 0 && deep > 0 && gain*float64(shallow) > tokens*float64(deep-shallow)
}

// deepen raises depths, which hold one draft or none, within limits and room
// further drafts. Streams take turns when the room is short, or the last ones
// would fall behind.
func (c *mtpDepthCosts) deepen(ready []*scheduledBatchRequest, depths, limits []int, room int) {
	tokens := float64(len(ready))
	reach := make([]float64, len(ready))
	for i, r := range ready {
		if depths[i] > 0 {
			reach[i] = r.mtpAccepted.rate(0)
			tokens += reach[i]
		}
	}
	c.turn++
	for depth := 1; depth < maxMTPDepth; depth++ {
		var next []int
		gain := 0.0
		for k := range ready {
			i := (c.turn + k) % len(ready)
			if depths[i] == depth && limits[i] > depth && len(next) < room {
				reach[i] *= ready[i].mtpAccepted.rate(depth)
				gain += reach[i]
				next = append(next, i)
			}
		}
		if len(next) == 0 || !c.pays(depth, tokens, gain) {
			return
		}
		for _, i := range next {
			depths[i]++
		}
		tokens += gain
		room -= len(next)
	}
}
