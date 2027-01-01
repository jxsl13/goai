package classic

import (
	"math"
	"slices"
	"sync"
)

// Divide the sorted line into monotone buckets. Only the bucket
// containing the query needs a binary search. Empty buckets work too.
func newLineSearch(x [][]float64, cfg knnConfig, uniformVote bool) knnSearch {
	lo, hi := x[0][0], x[0][0]
	for _, r := range x {
		lo, hi = min(lo, r[0]), max(hi, r[0])
	}
	if !(lo >= -math.MaxFloat64 && hi <= math.MaxFloat64) {
		return nil
	}
	buckets := len(x) / 4
	scale := float64(buckets) / (hi - lo)
	if math.IsInf(scale, 0) {
		scale = 0
	}
	bin := func(v float64) int {
		if v <= lo || scale == 0 {
			return 0
		}
		if v >= hi {
			return buckets - 1
		}
		return min(buckets-1, int((v-lo)*scale))
	}
	starts := make([]int, buckets+1)
	for _, r := range x {
		starts[bin(r[0])]++
	}
	for i := 1; i < len(starts); i++ {
		starts[i] += starts[i-1]
	}
	// Reuse the neighbor representation for (coordinate, training index).
	pts := make([]neighbour, len(x))
	for i := len(x) - 1; i >= 0; i-- {
		r := x[i]
		b := bin(r[0])
		starts[b]--
		pts[starts[b]] = neighbour{r[0], i}
	}
	// Reverse scatter preserves training order within each bucket.
	// Equal coordinates always share a bucket and have identical distances
	// for every query. Only their first k indices can ever enter the result.
	kept := 0
	for i := range buckets {
		base := starts[i]
		part := pts[base:starts[i+1]]
		starts[i] = kept
		if len(part) > 16 {
			// A single repeated value is already in index order.
			same := true
			for _, p := range part[1:] {
				if p.dist != part[0].dist {
					same = false
					break
				}
			}
			if same {
				kept += copy(pts[kept:], part[:min(cfg.k, len(part))])
				continue
			}
			slices.SortFunc(part, compareNeighbors)
		} else {
			for j := 1; j < len(part); j++ {
				v := part[j]
				t := j
				for t > 0 && v.dist < part[t-1].dist {
					part[t] = part[t-1]
					t--
				}
				part[t] = v
			}
		}
		if len(part) <= cfg.k {
			if kept != base {
				copy(pts[kept:], part)
			}
			kept += len(part)
			continue
		}
		for _, p := range part {
			if kept >= cfg.k && pts[kept-cfg.k].dist == p.dist {
				continue
			}
			pts[kept] = p
			kept++
		}
	}
	pts = pts[:kept]
	starts[buckets] = kept
	fallback := sync.OnceValue(func() *ballTree { return newBallTree(x, ballMetricOf(cfg.metric), true) })
	return func(row []float64, s *knnScratch) []neighbour {
		q := row[0]
		if math.IsNaN(q) {
			return fallback().kNNInto(row, cfg.k, &s.h)
		}
		b := bin(q)
		l, r := starts[b], starts[b+1]
		for l < r {
			mid := l + (r-l)/2
			if pts[mid].dist < q {
				l = mid + 1
			} else {
				r = mid
			}
		}
		if uniformVote {
			if window := lineVoteWindow(pts, l, q, cfg); window != nil {
				return window
			}
		}
		return mergeLine(pts, l, q, cfg, &s.h)
	}
}

// Merge the two distance-ordered streams directly into the worker buffer.
// Monotonicity survives rounding, underflow and overflow of the square.
// Only equal distances can put training indices out of rank order.
func mergeLine(pts []neighbour, split int, q float64, cfg knnConfig, h *knnHeap) []neighbour {
	h.reset(cfg.k)
	l, r := split-1, split
	out := h.items[:cfg.k]
	unordered := false
	for i := range out {
		var p neighbour
		if r == len(pts) || l >= 0 && q-pts[l].dist <= pts[r].dist-q {
			p = pts[l]
			l--
		} else {
			p = pts[r]
			r++
		}
		p.dist = lineDistance(p.dist-q, cfg.metric)
		if i > 0 && p.dist == out[i-1].dist && p.idx < out[i-1].idx {
			unordered = true
		}
		out[i] = p
	}
	h.items = out
	limit := out[len(out)-1].dist
	if l >= 0 && lineDistance(pts[l].dist-q, cfg.metric) == limit || r < len(pts) && lineDistance(pts[r].dist-q, cfg.metric) == limit {
		// A tie crosses the cutoff. Heapify only in this case and examine
		// the rest of the tie on both sides, preferring earlier training rows.
		for i := len(out)/2 - 1; i >= 0; i-- {
			h.down(i)
		}
		for ; l >= 0 && lineDistance(pts[l].dist-q, cfg.metric) == limit; l-- {
			h.consider(neighbour{limit, pts[l].idx})
		}
		for ; r < len(pts) && lineDistance(pts[r].dist-q, cfg.metric) == limit; r++ {
			h.consider(neighbour{limit, pts[r].idx})
		}
		return h.ranked()
	}
	if unordered {
		return h.ranked()
	}
	return out
}

func lineDistance(d float64, metric KNNMetric) float64 {
	if metric == KNNManhattan {
		return math.Abs(d)
	}
	return math.Sqrt(d * d)
}

// A uniform classifier reads only indices, so it can vote straight from
// the read-only coordinate array. The window straddles the insertion
// point. Slide right while the first excluded point on the right is
// nearer than the left endpoint. Both distances vary monotonically.
func lineVoteWindow(pts []neighbour, split int, q float64, cfg knnConfig) []neighbour {
	k := cfg.k
	lo, hi := max(0, split-k), min(split, len(pts)-k)
	for lo < hi {
		mid := lo + (hi-lo)/2
		if q-pts[mid].dist > pts[mid+k].dist-q {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	end := lo + k
	// Check both excluded points using the actual rounded metric. Equal
	// distances can require noncontiguous indices, including at infinity.
	limit := lineDistance(max(math.Abs(q-pts[lo].dist), math.Abs(q-pts[end-1].dist)), cfg.metric)
	if lo > 0 && lineDistance(q-pts[lo-1].dist, cfg.metric) <= limit || end < len(pts) && lineDistance(pts[end].dist-q, cfg.metric) <= limit {
		return nil
	}
	return pts[lo:end:end]
}
