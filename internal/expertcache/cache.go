// Package expertcache decides which experts of a mixture-of-experts layer stay
// in memory when not all of them fit.
package expertcache

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// halfLife is the number of tokens after which a selection counts half.
const halfLife = 512

const absent = -1

// Placement is an expert and the slot that holds it.
type Placement struct{ Expert, Slot int }

// Pass is a set of experts that are in memory at the same time.
type Pass struct {
	// Hits are in their slots already.
	Hits []Placement
	// Loads must be read into their slots before the pass runs. The previous
	// pass does not use these slots, so it can run in the meantime.
	Loads []Placement
}

// Cache tracks the experts of one layer. It holds no weights. A Cache must not
// be used concurrently.
type Cache struct {
	slotOf   []int     // by expert, or absent
	expertAt []int     // by slot, or absent
	score    []float64 // decayed demand by expert
	selected []int     // selections by expert in the current batch
}

// New returns an empty cache. It needs at least two slots, so that one can be
// filled while the other is in use.
func New(experts, slots int) (*Cache, error) {
	if slots < 2 || experts < slots {
		return nil, fmt.Errorf("expertcache: cannot keep %d of %d experts", slots, experts)
	}
	c := &Cache{
		slotOf: make([]int, experts), expertAt: make([]int, slots),
		score: make([]float64, experts), selected: make([]int, experts),
	}
	c.Reset()
	return c, nil
}

// Reset forgets which experts are in memory, for example after a failed read.
func (c *Cache) Reset() {
	for i := range c.slotOf {
		c.slotOf[i] = absent
	}
	for i := range c.expertAt {
		c.expertAt[i] = absent
	}
}

// Slots returns the number of experts that fit.
func (c *Cache) Slots() int { return len(c.expertAt) }

// Plan places the experts that a batch of tokens selected. It returns one pass
// if they all fit and several otherwise. Each selected expert is in exactly one
// pass. The caller must load and run the passes in order, or call Reset.
//
// An expert that is selected often keeps its slot. The others take turns in a
// few slots, so that a long prompt does not empty the cache.
func (c *Cache) Plan(routes []uint32, tokens int) ([]Pass, error) {
	clear(c.selected)
	for _, expert := range routes {
		if int(expert) >= len(c.selected) {
			return nil, fmt.Errorf("expertcache: selected expert %d of %d", expert, len(c.selected))
		}
		c.selected[expert]++
	}
	decay := math.Exp2(-float64(tokens) / halfLife)
	// When the batch averages at least two selections per expert, a
	// repeated selection usually shares the first one's read. Keep one
	// full credit and scale repeats by batch size. Sparse batches and
	// individual decode steps keep their original frequency weighting.
	repeatWeight := 1.0
	if len(routes)/2 >= len(c.selected) && tokens > 1 {
		repeatWeight = 1 / float64(tokens)
	}
	var hits, missing, idle []int // idle holds slots, the others experts
	for expert, n := range c.selected {
		c.score[expert] *= decay
		if n == 0 {
			continue
		}
		c.score[expert] += 1 + float64(n-1)*repeatWeight
		if c.slotOf[expert] == absent {
			missing = append(missing, expert)
		} else {
			hits = append(hits, expert)
		}
	}
	if len(missing) == 0 {
		return []Pass{{Hits: c.placements(hits)}}, nil
	}
	idle = make([]int, 0, len(c.expertAt)-len(hits))
	for slot, expert := range c.expertAt {
		if expert == absent || c.selected[expert] == 0 {
			idle = append(idle, slot)
		}
	}
	c.byScore(missing) // the last ones stay longest
	if len(missing) <= len(idle) {
		return []Pass{{Hits: c.placements(hits), Loads: c.load(missing, idle)}}, nil
	}

	// Free some slots with a short first pass. From then on, one group of
	// experts is read while the previous group is in use.
	group := max(1, len(c.expertAt)/8)
	c.byScore(hits)
	first := min(max(0, 2*group-len(idle)), (len(hits)+1)/2)
	var passes []Pass
	if first > 0 {
		passes = append(passes, Pass{Hits: c.placements(hits[:first])})
	}
	hits = hits[first:]
	for len(missing) > 0 {
		var busy []Placement
		if n := len(passes); n > 0 {
			busy = slices.Concat(passes[n-1].Hits, passes[n-1].Loads)
		}
		// Hits that did not run yet must keep their slots.
		var free []int
		for slot, expert := range c.expertAt {
			if !slices.ContainsFunc(busy, func(p Placement) bool { return p.Slot == slot }) &&
				!slices.Contains(hits, expert) {
				free = append(free, slot)
			}
		}
		n := min(group, len(missing), len(free))
		pass := Pass{Hits: c.placements(hits)}
		pass.Loads = c.load(missing[:n], free)
		passes = append(passes, pass)
		hits, missing = nil, missing[n:]
	}
	return passes, nil
}

// byScore sorts experts from the least to the most used.
func (c *Cache) byScore(experts []int) {
	slices.SortFunc(experts, func(a, b int) int {
		return cmp.Or(cmp.Compare(c.score[a], c.score[b]), cmp.Compare(b, a))
	})
}

// load assigns experts to the least useful of the free slots.
func (c *Cache) load(experts, free []int) []Placement {
	value := func(slot int) float64 {
		if expert := c.expertAt[slot]; expert != absent {
			return c.score[expert]
		}
		return -1
	}
	if len(experts) <= 8 {
		// Decode needs only the first few victims. Move each minimum to
		// the front without changing the order of tied candidates.
		for i := range experts {
			best := i
			for j := i + 1; j < len(free); j++ {
				if value(free[j]) < value(free[best]) {
					best = j
				}
			}
			slot := free[best]
			copy(free[i+1:best+1], free[i:best])
			free[i] = slot
		}
	} else {
		slices.SortStableFunc(free, func(a, b int) int { return cmp.Compare(value(a), value(b)) })
	}
	loads := make([]Placement, len(experts))
	for i, expert := range experts {
		slot := free[i]
		if old := c.expertAt[slot]; old != absent {
			c.slotOf[old] = absent
		}
		c.expertAt[slot], c.slotOf[expert] = expert, slot
		loads[i] = Placement{expert, slot}
	}
	return loads
}

func (c *Cache) placements(experts []int) []Placement {
	out := make([]Placement, len(experts))
	for i, expert := range experts {
		out[i] = Placement{expert, c.slotOf[expert]}
	}
	return out
}
