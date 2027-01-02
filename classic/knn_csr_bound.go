package classic

import "math"

// For disjoint rows the cost is the sum of their norms (squared for
// L2). A shared coordinate subtracts twice its product for L2, or twice
// the common magnitude for L1 when both signs agree. Use these estimates
// only to reject candidates, keeping the ordered merge for all survivors.
func (p *csrKNN) filterCandidates(q csrRow, s *knnScratch, pivot int, l1 bool, visit func(int)) (float64, bool) {
	var total float64
	budget := len(p.norms)
	for j, col := range q.cols {
		budget -= len(p.list(col))
		v := q.vals[j]
		if l1 {
			total += math.Abs(v)
		} else {
			total += v * v
		}
	}
	// A dominant pivot with enough rows can end the search early.
	// Also leave very long lists to the ordinary pivot and scan path.
	peak := math.Abs(q.vals[pivot])
	if !l1 {
		peak *= peak
	}
	if budget < 0 || math.IsInf(total, 0) || peak > total*.8 && len(p.list(q.cols[pivot])) >= p.cfg.k {
		return 0, false
	}
	if len(s.correction) < len(p.norms) {
		s.correction = make([]float64, len(p.norms))
	}
	sums := s.correction
	touched := s.histogram[:0]
	tag := s.generation
	for j, col := range q.cols {
		v := q.vals[j]
		lo, hi := p.offsets[col], p.offsets[col+1]
		values := p.posted[lo:hi]
		for a, i := range p.ids[lo:hi] {
			u := values[a]
			term := u * v
			if l1 {
				term = 0
				if math.Signbit(u) == math.Signbit(v) {
					term = min(math.Abs(u), math.Abs(v))
				}
			}
			if s.marks[i] != tag {
				s.marks[i] = tag
				sums[i] = term
				touched = append(touched, i)
			} else {
				sums[i] += term
			}
		}
	}
	s.histogram = touched
	// Keep the k smallest upper bounds. The true kth cost cannot
	// exceed the worst of them, even if a disjoint row is nearer.
	h := &s.h
	for _, i := range touched {
		base := total + p.rowNorm[i]
		// At most 64 terms. Twice the sum of absolute shared products
		// is bounded by the two squared norms. The same holds for shared
		// L1 magnitudes. Allow 1e-10 of the uncorrected sum for rounding
		// in both orders and 1e-280 for subnormals. Replay on overflow.
		estimate := base - 2*sums[i]
		gap := base*1e-10 + 1e-280
		sums[i] = estimate - gap
		upper := estimate + gap
		if upper >= 0 && upper < math.Inf(1) {
			h.consider(neighbour{upper, i})
		} else {
			sums[i] = 0
		}
	}
	bound := math.Inf(1)
	if h.full() {
		bound = h.worst()
		if !l1 {
			next := math.Nextafter(math.Sqrt(bound), math.Inf(1))
			bound = next * next
		}
	}
	h.reset(p.cfg.k)
	for _, i := range touched {
		if !(sums[i] > bound) {
			visit(i)
		}
	}
	return total, true
}

// A small neighborhood in a dataset dominated by one coordinate
// usually finishes after one posting list. Sample only to decide
// whether to build the optional value index, never to skip a row.
func (p *csrKNN) useBounds() bool {
	n := len(p.norms)
	if n < 128 || p.longest > 32 || p.mask < p.x.Cols-1 {
		return false
	}
	spread := 0
	for j := range 32 {
		i := j*(n/32) + j*(n%32)/32
		row := p.x.row(i)
		budget := n
		var peak, total float64
		for a, v := range row.vals {
			budget -= len(p.list(row.cols[a]))
			peak = max(peak, math.Abs(v))
			total += v * v
		}
		if budget >= 0 && (p.cfg.k > 16 || peak*peak < .75*total) {
			spread++
			if spread == 4 {
				return true
			}
		}
	}
	return false
}

// Only collision-free columns reach here. The posting IDs are already
// in training order, so one forward scan stores the corresponding values.
// Use the offsets as cursors during construction, then restore the starts
// from the preceding ends before publishing the index.
func (p *csrKNN) indexBounds() {
	n := len(p.norms)
	data := make([]float64, n+len(p.x.Values))
	p.rowNorm, p.posted = data[:n:n], data[n:]
	for i, r := range p.norms {
		p.rowNorm[i] = r.dist
	}
	for j, col := range p.x.ColInd {
		p.posted[p.offsets[col]] = p.x.Values[j]
		p.offsets[col]++
	}
	copy(p.offsets[1:], p.offsets)
	p.offsets[0] = 0
}
