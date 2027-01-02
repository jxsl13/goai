package classic

import (
	"fmt"
	"math"
	"slices"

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

type csrRadius struct {
	x     CSR
	limit float64
	l1    bool
	csrPostings
	small         []int
	ranges        []csrRange
	lower, upper  float64
	norms, posted []float64
	common        int
	signSplit     []int
	requiredEnd   []int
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
	p := &csrRadius{x: x, limit: eps, l1: l1, csrPostings: indexCSR(x), ranges: make([]csrRange, n)}
	if !l1 {
		p.limit *= eps
	}
	// Both orders sum at most 64 nonnegative contributions. Allow
	// 1024 binary64 epsilons for the two reductions and squared terms.
	// Exclude extreme radii so this also dominates subnormal errors.
	fast := p.limit >= 1e-280 && p.limit <= 1e280
	p.lower, p.upper = p.limit*(1-0x1p-42), p.limit*(1+0x1p-42)
	// A dense feature such as a bias bit otherwise defeats every
	// disjoint-support check. Only rows with this exact value can
	// use the shortcut. Other rows retain the full ordered merge.
	common := -1
	var value float64
	if fast && n >= 256 && p.mask >= x.Cols-1 && x.RowPtr[1] <= 32 {
		for j, col := range x.row(0).cols {
			if len(p.list(col)) >= n-n/8 && p.repeatedValue(col, x.Values[j]) {
				common, value = col, x.Values[j]
				break
			}
		}
	}
	p.common = common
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
			matched := common < 0
			for j := start; j < end; j++ {
				if x.ColInd[j] == common {
					matched = x.Values[j] == value
					continue
				}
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
			if !matched {
				r.anchor = 0
			}
		}
		p.ranges[i] = r
	}
	if common < 0 && fast && n >= 256 && p.mask >= x.Cols-1 && len(p.small) < n/2 && p.useRadiusBounds() {
		p.prepareRadiusBounds()
	} else if len(p.small) >= 32 && len(p.small) < n && p.mask >= x.Cols-1 {
		p.partitionRequired()
	}
	return p
}

func (p *csrRadius) posting(j int) []int {
	return p.list(p.x.ColInd[j])
}

// Merge sorted columns so each nonzero difference contributes in
// exactly the same order as in the dense distance predicate.
func (p *csrRadius) near(i, j int) bool {
	// Disjoint masks prove that only the anchor can be shared.
	// A collision or uncertain rounding takes the ordered merge below.
	u, w := &p.ranges[i], &p.ranges[j]
	if u.anchor == w.anchor {
		if u.anchor != 0 && (u.mask[0]&w.mask[0]|u.mask[1]&w.mask[1]) == 0 {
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
	} else if u.anchor != 0 && w.anchor != 0 {
		// A mandatory coordinate must be present in both rows. A zero
		// mask bit proves absence unless the coordinate was factored out.
		if col := w.anchor - 1; col >= 0 && col != p.common && u.mask[(col>>6)&1]&(1<<uint(col&63)) == 0 {
			return false
		}
		if col := u.anchor - 1; col >= 0 && col != p.common && w.mask[(col>>6)&1]&(1<<uint(col&63)) == 0 {
			return false
		}
	}
	a, b := p.x.row(i), p.x.row(j)
	if len(a.cols) > 0 && len(b.cols) > 0 && len(a.cols) <= 8 && len(b.cols) <= 8 && a.cols[0] == b.cols[0] {
		return knnShortCost(a, b, p.l1) <= p.limit
	}
	return csrDistance(a, b, p.l1, p.limit) <= p.limit
}

type csrCandidates struct {
	seen, buf, all []int
	correction     []float64
}

func (p *csrRadius) candidates(i int, s *csrCandidates) []int {
	r := &p.ranges[i]
	if r.lo == r.hi || len(p.small) == len(p.ranges) {
		return p.small
	}
	if r.small && p.requiredEnd != nil {
		return p.smallCandidates(i, s)
	}
	if r.anchor > 0 && p.posted != nil {
		// A mandatory coordinate with opposite sign would alone
		// exceed the radius. The list is collision-free here.
		lo, hi := p.signRange(r.anchor-1, r.value)
		return p.ids[lo:hi]
	}
	if p.posted != nil {
		if ids, ok := p.boundedRadius(i, s); ok {
			return ids
		}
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
			return s.allRows(len(p.ranges))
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
	if m.fitSets(x, labels) {
		return
	}
	n := len(labels)
	p := newCSRRadius(x, m.cfg.eps, m.cfg.metric == DBSCANManhattan)
	workers := min(8, (n+511)/512)
	parallel.Rows(workers, func(lo, hi int) {
		var s csrCandidates
		for i := lo * n / workers; i < hi*n/workers; i++ {
			minimum := m.cfg.minSamples
			if minimum == 1 {
				m.core[i] = true
				continue
			}
			// A small group near the origin can establish a core
			// before materializing the union of its posting lists.
			if p.ranges[i].small && minimum <= 32 && len(p.small) >= minimum && len(p.small) < n &&
				p.enough(i, p.small[:min(len(p.small), 32)], minimum) {
				m.core[i] = true
				continue
			}
			m.core[i] = p.enough(i, p.candidates(i, &s), minimum)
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
			// Only the serial expansion mutates this list. Already
			// assigned rows cannot join another cluster. Advancing
			// the sorted prefix once avoids scanning it at every core.
			sorted := (p.posted != nil || p.requiredEnd != nil) && p.ranges[cur].small
			if sorted {
				for len(p.small) > 0 && labels[p.small[0]] >= 0 {
					p.small = p.small[1:]
				}
			}
			depth := len(stack)
			for _, j := range p.candidates(cur, &s) {
				if labels[j] < 0 && p.near(cur, j) {
					labels[j] = id
					remaining--
					if m.core[j] {
						stack = append(stack, j)
					}
				}
			}
			// Small candidates start with the low-norm rows. Pop
			// these first so newly assigned prefixes retire sooner.
			// Cluster seeds still follow the original input order.
			if sorted && p.requiredEnd != nil {
				slices.Reverse(stack[depth:])
			}
		}
		id++
	}
}

func (p *csrRadius) enough(i int, ids []int, left int) bool {
	for a, j := range ids {
		if len(ids)-a < left {
			return false
		}
		if i == j || p.near(i, j) {
			left--
			if left == 0 {
				return true
			}
		}
	}
	return false
}
