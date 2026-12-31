package classic

import (
	"math"
	"slices"
	"sync"
)

// Divide the sorted line into monotone buckets. Only the bucket
// containing the query needs a binary search. Empty buckets work too.
func newLineSearch(x [][]float64, cfg knnConfig) knnSearch {
	lo, hi := x[0][0], x[0][0]
	for _, r := range x {
		lo, hi = min(lo, r[0]), max(hi, r[0])
	}
	if !(lo >= -math.MaxFloat64 && hi <= math.MaxFloat64) {
		return nil
	}
	buckets := len(x) / 8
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
	for i, r := range x {
		b := bin(r[0])
		starts[b]--
		pts[starts[b]] = neighbour{r[0], i}
	}
	for i := range buckets {
		slices.SortFunc(pts[starts[i]:starts[i+1]], compareNeighbors)
	}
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
		l--
		h := &s.h
		h.reset(cfg.k)
		// Both streams are monotone in distance, including when a square
		// underflows or overflows. Visit every tie at the outer boundary.
		for l >= 0 || r < len(pts) {
			var p neighbour
			if r == len(pts) || l >= 0 && q-pts[l].dist <= pts[r].dist-q {
				p = pts[l]
				l--
			} else {
				p = pts[r]
				r++
			}
			d := p.dist - q
			if cfg.metric == KNNManhattan {
				d = math.Abs(d)
			} else {
				d = math.Sqrt(d * d)
			}
			if h.full() && d > h.worst() {
				break
			}
			h.consider(neighbour{d, p.idx})
		}
		return h.ranked()
	}
}
