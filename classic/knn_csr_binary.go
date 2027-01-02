package classic

import (
	"math"
	"slices"
)

// An explicit zero takes the ordinary ordered merge path.
func unitEntries(values []float64) bool {
	for _, v := range values {
		if v != 1 {
			return false
		}
	}
	return true
}

// On binary rows Manhattan and squared Euclidean distances equal
// |x|+|q|-2|x intersect q|. Each support has at most 2^29 entries,
// so the counts fit int32 and distinct roots cannot round to a tie.
func (p *csrKNN) binaryNeighbors(q csrRow, s *knnScratch) []neighbour {
	h := &s.h
	tag := s.generation
	n := len(p.norms)
	exact := p.mask >= p.x.Cols-1
	// A posting list preserves row order. If its first k rows are
	// exact copies, no later row can improve on these zero distances.
	if exact && len(q.cols) > 0 {
		ids := p.list(q.cols[0])
		if len(ids) >= h.k {
			for _, i := range ids[:h.k] {
				if !slices.Equal(q.cols, p.x.row(i).cols) {
					break
				}
				h.items = append(h.items, neighbour{idx: i})
			}
			if h.full() {
				return h.items
			}
			h.items = h.items[:0]
		}
	}
	if cap(s.packedScores) < n {
		s.packedScores = make([]int32, n)
	}
	scores := s.packedScores[:n]
	touched := s.histogram[:0]
	for _, col := range q.cols {
		for _, i := range p.list(col) {
			if s.marks[i] != tag {
				s.marks[i] = tag
				touched = append(touched, i)
				if !exact {
					// Folded posting lists can include unrelated columns or even
					// the same row twice. Verify the entire row once in that case.
					scores[i] = int32(csrDistance(p.x.row(i), q, true, math.Inf(1)))
					continue
				}
				scores[i] = int32(p.x.RowPtr[i+1] - p.x.RowPtr[i] + len(q.cols))
			}
			if exact {
				scores[i] -= 2
			}
		}
	}
	s.histogram = touched
	for _, i := range touched {
		h.consider(neighbour{float64(scores[i]), i})
	}
	// Every unvisited row has disjoint support. Adding the same query
	// cardinality preserves the order by training norm and row index.
	for _, r := range p.norms {
		candidate := neighbour{r.dist + float64(len(q.cols)), r.idx}
		if h.full() && !worseThan(h.items[0], candidate) {
			break
		}
		if s.marks[r.idx] != tag {
			h.consider(candidate)
		}
	}
	nb := h.ranked()
	if p.cfg.metric != KNNManhattan {
		for i := range nb {
			nb[i].dist = math.Sqrt(nb[i].dist)
		}
	}
	return nb
}
