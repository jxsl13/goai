package classic

import (
	"cmp"
	"math"
	"slices"
)

// A high-frequency coordinate is worth factoring out only if its
// value also repeats. Each row is checked again during construction.
func (p *csrRadius) repeatedValue(col int, value float64) bool {
	n := len(p.ranges)
	hits := 0
	for sample := range 16 {
		i := sample*(n/16) + sample*(n%16)/16
		row := p.x.row(i)
		for j, c := range row.cols {
			if c == col && row.vals[j] == value {
				hits++
				break
			}
		}
	}
	return hits >= 12
}

// A single required coordinate or a dense group of neighbors favors
// the original short posting scan. Count multi-column prefixes whose
// first alternative posting is outside the radius. This only selects
// an algorithm. It never removes candidates.
func (p *csrRadius) useRadiusBounds() bool {
	n := len(p.ranges)
	missed := 0
	for sample := range 32 {
		i := sample*(n/32) + sample*(n%32)/32
		r := &p.ranges[i]
		if r.small || r.anchor >= 0 {
			continue
		}
		ids := p.posting(r.lo)
		if len(ids) > 1 {
			j := ids[0]
			if j == i {
				j = ids[1]
			}
			if !p.near(i, j) {
				missed++
			}
		}
	}
	if missed < 2 {
		return false
	}
	for i := range p.ranges {
		if p.ranges[i].anchor == 0 {
			return false
		}
	}
	return true
}

func (p *csrRadius) prepareRadiusBounds() {
	n := len(p.ranges)
	data := make([]float64, n+len(p.x.Values))
	p.norms, p.posted = data[:n:n], data[n:]
	p.fillValues(p.x, p.posted)
	// Partition each collision-free posting into nonnegative and
	// negative entries, keeping the values aligned with their row IDs.
	p.signSplit = make([]int, p.x.Cols)
	for col := range p.signSplit {
		lo, hi := p.offsets[col], p.offsets[col+1]
		for lo < hi {
			if p.posted[lo] >= 0 {
				lo++
				continue
			}
			hi--
			p.ids[lo], p.ids[hi] = p.ids[hi], p.ids[lo]
			p.posted[lo], p.posted[hi] = p.posted[hi], p.posted[lo]
		}
		p.signSplit[col] = lo
	}
	for i, r := range p.ranges {
		if p.l1 {
			p.norms[i] = r.rest + math.Abs(r.value)
		} else {
			p.norms[i] = r.rest + r.value*r.value
		}
	}
	// Visiting the lightest rows first gives short core tests a chance
	// to finish before constructing a posting union. For disjoint rows
	// the norm sum also provides a monotone stopping condition.
	slices.SortFunc(p.small, func(i, j int) int { return cmp.Compare(p.norms[i], p.norms[j]) })
}

func (p *csrRadius) signRange(col int, v float64) (int, int) {
	if v < 0 {
		return p.signSplit[col], p.offsets[col+1]
	}
	return p.offsets[col], p.signSplit[col]
}

// Every row has at most 32 entries. As in k-NN, twice the sum of
// absolute corrections is bounded by the uncorrected cost. Allow
// 1e-10 of that scale for rounding across the two orders and 1e-280
// for subnormals. Only discard a strict miss. An indeterminate
// estimate or a boundary case still goes through near.
func (p *csrRadius) boundedRadius(i int, s *csrCandidates) ([]int, bool) {
	q := p.x.row(i)
	n := len(p.ranges)
	budget := n
	for j, col := range q.cols {
		lo, hi := p.signRange(col, q.vals[j])
		budget -= hi - lo
	}
	if budget < 0 {
		return nil, false
	}
	if s.seen == nil {
		s.seen = make([]int, n)
	}
	if s.correction == nil {
		s.correction = make([]float64, n)
	}
	tag := i + 1
	touched := s.buf[:0]
	// Opposite signs contribute no L1 correction. For L2 omitting
	// negative products can only lower the distance estimate, so
	// every accepted candidate still needs the exact predicate.
	for j, col := range q.cols {
		v := q.vals[j]
		lo, hi := p.signRange(col, v)
		values := p.posted[lo:hi]
		for a, id := range p.ids[lo:hi] {
			term := v * values[a]
			if p.l1 {
				term = min(math.Abs(v), math.Abs(values[a]))
			}
			if s.seen[id] != tag {
				s.seen[id] = tag
				s.correction[id] = term
				touched = append(touched, id)
			} else {
				s.correction[id] += term
			}
		}
	}
	out := touched[:0]
	total := p.norms[i]
	for _, j := range touched {
		base := total + p.norms[j]
		if !(base-2*s.correction[j] > p.limit+base*1e-10+1e-280) {
			out = append(out, j)
		}
	}
	// Outside the same-sign union, every difference has magnitude
	// at least that of either input. Both rows must be small, and
	// the sum of their norms is a lower bound up to rounding.
	if p.ranges[i].small {
		for _, j := range p.small {
			if total+p.norms[j] > p.upper {
				break
			}
			if s.seen[j] != tag {
				out = append(out, j)
			}
		}
	}
	s.buf = out
	return out, true
}
