package classic

import (
	"cmp"
	"slices"
)

// Outside the origin radius a row requires a neighbor to share at
// least one entry of its selected prefix (or its mandatory column).
// Move those postings to the front of each collision-free list. Keep
// the full lists for ordinary queries. Small rows are handled separately.
func (p *csrRadius) partitionRequired() {
	p.requiredEnd = make([]int, p.x.Cols)
	for col := range p.requiredEnd {
		end := p.offsets[col]
		for j := end; j < p.offsets[col+1]; j++ {
			r := &p.ranges[p.ids[j]]
			if !r.small && col >= p.x.ColInd[r.lo] && col <= p.x.ColInd[r.hi-1] {
				p.ids[end], p.ids[j] = p.ids[j], p.ids[end]
				end++
			}
		}
		p.requiredEnd[col] = end
	}
	// This ordering is only a heuristic. A row without an available
	// norm may move earlier, but ordering never excludes a candidate.
	slices.SortFunc(p.small, func(i, j int) int { return cmp.Compare(p.ranges[i].rest, p.ranges[j].rest) })
}

func (p *csrRadius) smallCandidates(i int, s *csrCandidates) []int {
	q := p.x.row(i)
	extra := 0
	for _, col := range q.cols {
		extra += p.requiredEnd[col] - p.offsets[col]
	}
	if extra == 0 {
		return p.small
	}
	if extra >= len(p.ranges)-len(p.small) {
		return s.allRows(len(p.ranges))
	}
	if s.seen == nil {
		s.seen = make([]int, len(p.ranges))
	}
	s.buf = append(s.buf[:0], p.small...)
	for _, col := range q.cols {
		for _, id := range p.ids[p.offsets[col]:p.requiredEnd[col]] {
			if s.seen[id] != i+1 {
				s.seen[id] = i + 1
				s.buf = append(s.buf, id)
			}
		}
	}
	return s.buf
}

func (s *csrCandidates) allRows(n int) []int {
	if s.all == nil {
		s.all = make([]int, n)
		for j := range s.all {
			s.all[j] = j
		}
	}
	return s.all
}
