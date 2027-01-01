package classic

import (
	"fmt"
	"math"
	"math/bits"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR clusters compressed sparse observations with the same radius,
// self count and input-order border ownership as [DBSCAN.Fit]. The
// returned labels alias the fitted model. The input is not retained.
func (m *DBSCAN) FitCSR(x CSR) ([]int, error) {
	n := len(x.RowPtr) - 1
	if n < 1 || !(m.cfg.eps > 0) || m.cfg.minSamples < 1 {
		return nil, fmt.Errorf("classic: DBSCAN.FitCSR needs rows, positive eps and minSamples")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	m.core = make([]bool, n)
	labels := make([]int, n)
	for i := range labels {
		labels[i] = DBSCANLabelNoise
	}
	if m.cfg.minSamples <= n {
		m.fitCSR(x, labels)
	}
	m.labels, m.fitted = labels, true
	return labels, nil
}

// Each posting lists the rows storing a feature. For very wide spaces,
// fold columns into buckets to keep the table proportional to stored
// entries. Collisions can only add candidates to exact verification.
type csrRadius struct {
	x                   CSR
	limit               float64
	l1                  bool
	mask                int
	offsets, ids, small []int
	ranges              []csrRange
	lower, upper        float64
}

type csrRange struct {
	lo, hi      int
	small       bool
	anchor      int
	value, rest float64
	mask        [2]uint64
}

func newCSRRadius(x CSR, eps float64, l1 bool) *csrRadius {
	n := len(x.RowPtr) - 1
	size := 1 << bits.Len(uint(min(x.Cols, len(x.Values))))
	p := &csrRadius{x: x, limit: eps, l1: l1, mask: size - 1, offsets: make([]int, size+1), ids: make([]int, len(x.Values)), ranges: make([]csrRange, n)}
	if !l1 {
		p.limit *= eps
	}
	// Both orders sum at most 64 nonnegative contributions. Allow
	// 1024 binary64 epsilons for the two reductions and squared terms.
	// Exclude extreme radii so this also dominates subnormal errors.
	fast := p.limit >= 1e-280 && p.limit <= 1e280
	p.lower, p.upper = p.limit*(1-0x1p-42), p.limit*(1+0x1p-42)
	for _, col := range x.ColInd {
		p.offsets[col&p.mask]++
	}
	for i := 1; i < len(p.offsets); i++ {
		p.offsets[i] += p.offsets[i-1]
	}
	for i := n - 1; i >= 0; i-- {
		for _, col := range x.ColInd[x.RowPtr[i]:x.RowPtr[i+1]] {
			b := col & p.mask
			p.offsets[b]--
			p.ids[p.offsets[b]] = i
		}
	}
	for i, end := range x.RowPtr[1:] {
		start := x.RowPtr[i]
		r := csrRange{lo: start, hi: end, small: true}
		best := len(x.Values) + 1
		var total float64
		for j := start; j < end; j++ {
			v := x.Values[j]
			cost := math.Abs(v)
			if !l1 {
				cost = v * v
			}
			// A neighbor missing all features in this prefix would pay
			// at least its full cost, even at a rounded radius boundary.
			if r.small {
				if l1 {
					total += cost
				} else {
					total += v * v
				}
				if total > p.limit {
					r.hi = j + 1
					r.small = false
				}
			}
			// A single mandatory feature is enough. Prefer its shortest list.
			if cost > p.limit {
				if count := len(p.posting(j)); count < best {
					best = count
					r = csrRange{lo: j, hi: j + 1}
				}
			}
		}
		if r.small {
			p.small = append(p.small, i)
		}
		if fast && end-start <= 32 {
			// A negative anchor compares whole supports. A positive
			// anchor factors out one common mandatory coordinate.
			r.anchor = -1
			if !r.small && r.hi == r.lo+1 {
				r.anchor = x.ColInd[r.lo] + 1
				r.value = x.Values[r.lo]
			}
			for j := start; j < end; j++ {
				if r.anchor > 0 && j == r.lo {
					continue
				}
				col, v := x.ColInd[j], x.Values[j]
				r.mask[(col>>6)&1] |= 1 << uint(col&63)
				if l1 {
					r.rest += math.Abs(v)
				} else {
					r.rest += v * v
				}
			}
		}
		p.ranges[i] = r
	}
	return p
}

func (p *csrRadius) posting(j int) []int {
	b := p.x.ColInd[j] & p.mask
	return p.ids[p.offsets[b]:p.offsets[b+1]]
}

// Merge sorted columns so each nonzero difference contributes in
// exactly the same order as in the dense distance predicate.
func (p *csrRadius) near(i, j int) bool {
	// Disjoint masks prove that only the anchor can be shared.
	// A collision or uncertain rounding takes the ordered merge below.
	u, w := &p.ranges[i], &p.ranges[j]
	if u.anchor != 0 && u.anchor == w.anchor && (u.mask[0]&w.mask[0]|u.mask[1]&w.mask[1]) == 0 {
		delta := u.value - w.value
		cost := u.rest + w.rest
		if p.l1 {
			cost += math.Abs(delta)
		} else {
			cost += delta * delta
		}
		if cost < p.lower {
			return true
		}
		if cost > p.upper {
			return false
		}
	}
	x := &p.x
	a, ae := x.RowPtr[i], x.RowPtr[i+1]
	b, be := x.RowPtr[j], x.RowPtr[j+1]
	var sum float64
	for a < ae || b < be {
		var v float64
		switch {
		case b == be || a < ae && x.ColInd[a] < x.ColInd[b]:
			v = x.Values[a]
			a++
		case a == ae || x.ColInd[b] < x.ColInd[a]:
			v = -x.Values[b]
			b++
		default:
			v = x.Values[a] - x.Values[b]
			a++
			b++
		}
		if p.l1 {
			sum += math.Abs(v)
		} else {
			sum += v * v
		}
		if sum > p.limit {
			return false
		}
	}
	return true
}

type csrCandidates struct{ seen, buf, all []int }

func (p *csrRadius) candidates(i int, s *csrCandidates) []int {
	r := &p.ranges[i]
	if r.lo == r.hi || len(p.small) == len(p.ranges) {
		return p.small
	}
	if !r.small && r.hi-r.lo == 1 && p.x.Cols <= p.mask+1 {
		return p.posting(r.lo)
	}
	// Do not traverse more posting entries than a complete scan.
	budget := len(p.ranges)
	if r.small {
		budget -= len(p.small)
	}
	for j := r.lo; j < r.hi; j++ {
		budget -= len(p.posting(j))
		if budget <= 0 {
			if s.all == nil {
				s.all = make([]int, len(p.ranges))
				for i := range s.all {
					s.all[i] = i
				}
			}
			return s.all
		}
	}
	if s.seen == nil {
		s.seen = make([]int, len(p.ranges))
	}
	// Disjoint supports can only be neighbors when both observations
	// lie within the radius of the origin. Include those rows too.
	s.buf = s.buf[:0]
	if r.small {
		for _, id := range p.small {
			s.seen[id] = i + 1
		}
		s.buf = append(s.buf, p.small...)
	}
	for j := r.lo; j < r.hi; j++ {
		for _, id := range p.posting(j) {
			if s.seen[id] != i+1 {
				s.seen[id] = i + 1
				s.buf = append(s.buf, id)
			}
		}
	}
	return s.buf
}

func (m *DBSCAN) fitCSR(x CSR, labels []int) {
	n := len(labels)
	p := newCSRRadius(x, m.cfg.eps, m.cfg.metric == DBSCANManhattan)
	workers := min(8, (n+511)/512)
	parallel.Rows(workers, func(lo, hi int) {
		var s csrCandidates
		for i := lo * n / workers; i < hi*n/workers; i++ {
			left := m.cfg.minSamples
			if left == 1 {
				m.core[i] = true
				continue
			}
			ids := p.candidates(i, &s)
			for a, j := range ids {
				if len(ids)-a < left {
					break
				}
				if i == j || p.near(i, j) {
					left--
					if left == 0 {
						m.core[i] = true
						break
					}
				}
			}
		}
	})
	var s csrCandidates
	var stack []int
	id, remaining := 0, n
	for i := range labels {
		if !m.core[i] || labels[i] >= 0 {
			continue
		}
		labels[i] = id
		remaining--
		stack = append(stack, i)
		for len(stack) > 0 {
			if remaining == 0 {
				return
			}
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for _, j := range p.candidates(cur, &s) {
				if labels[j] < 0 && p.near(cur, j) {
					labels[j] = id
					remaining--
					if m.core[j] {
						stack = append(stack, j)
					}
				}
			}
		}
		id++
	}
}
