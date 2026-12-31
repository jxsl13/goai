package classic

import (
	"math"
	"sync"
)

// Reuse grouped row headers across EM iterations. No feature or weight
// data is copied. Each group maintains the original observation order.
type gmmGroups struct {
	offsets       []int
	rows, weights [][]float64
}

// Retain only bounded scratch and erase all references to the caller's
// data before returning a workspace to the pool.
var gmmGroupPool sync.Pool

func (g *gmmGroups) release() {
	if cap(g.rows) > 1<<16 || cap(g.weights) > 1<<16 || cap(g.offsets) > 1<<12 {
		return
	}
	clear(g.rows)
	clear(g.weights)
	gmmGroupPool.Put(g)
}

func newGMMGroups(x [][]float64, k int) *gmmGroups {
	n := len(x)
	if k < 2 || n*len(x[0])*k < 1<<14 {
		return nil
	}
	// Zero-weight products can still propagate NaNs when sums or
	// centered differences overflow. Keep explicit zeros for extreme input.
	limit := math.MaxFloat64 / (4 * float64(n))
	for _, row := range x {
		for _, v := range row {
			if !(math.Abs(v) <= limit) {
				return nil
			}
		}
	}
	g, _ := gmmGroupPool.Get().(*gmmGroups)
	if g == nil {
		g = new(gmmGroups)
	}
	if cap(g.offsets) < k+1 {
		g.offsets = make([]int, k+1)
	} else {
		g.offsets = g.offsets[:k+1]
		clear(g.offsets)
	}
	if len(g.rows) < n {
		g.rows = make([][]float64, n)
	}
	return g
}

// Convert counts into end offsets. Filling backwards turns each end
// into its start without a second set of cursors.
func (g *gmmGroups) ends() {
	sum := 0
	for c, count := range g.offsets {
		sum += count
		g.offsets[c] = sum
	}
}

func (g gmmGroups) initial(x, resp [][]float64, labels []int) *gmmGroups {
	for _, c := range labels {
		g.offsets[c]++
	}
	g.ends()
	for i := len(x) - 1; i >= 0; i-- {
		c := labels[i]
		g.offsets[c]--
		j := g.offsets[c]
		g.rows[j] = x[i]
		resp[j][c] = 1
	}
	// The E-step overwrites every responsibility in original row order.
	// Only the value copy borrows the caller's slice of headers.
	g.weights = resp
	return &g
}

// Select grouped accumulation only when most weights are exactly zero.
// Sampling decides whether to count, never whether to drop a term.
func (g *gmmGroups) active(x, resp [][]float64) *gmmGroups {
	if g == nil {
		return nil
	}
	k := len(g.offsets) - 1
	if k < 4 {
		return nil
	}
	sample := resp[:min(32, len(resp))]
	active := 0
	for _, row := range sample {
		for _, v := range row {
			if v != 0 {
				active++
			}
		}
	}
	if active*2 > len(sample)*k {
		return nil
	}
	clear(g.offsets)
	total := 0
	for _, row := range resp {
		for c, v := range row {
			if v != 0 {
				if !(v > 0 && v <= 1) {
					return nil
				}
				total++
				g.offsets[c]++
			}
		}
	}
	// Bound scratch to four pairs of headers per observation.
	if total > len(x)*min(4, k/2) {
		return nil
	}
	g.ends()
	if len(g.rows) < total {
		g.rows = make([][]float64, total)
	}
	if len(g.weights) < total {
		g.weights = make([][]float64, total)
	}
	for i := len(resp) - 1; i >= 0; i-- {
		for c, v := range resp[i] {
			if v != 0 {
				g.offsets[c]--
				j := g.offsets[c]
				g.rows[j], g.weights[j] = x[i], resp[i]
			}
		}
	}
	return g
}
