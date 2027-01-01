package classic

import (
	"cmp"
	"math"
	"slices"
)

// lineOrder returns nil for either direction of monotone input. In that
// case the input order is already a valid traversal of the line.
func lineOrder(x [][]float64, scratch []int) ([]int, bool) {
	asc, desc := true, true
	prev := x[0][0]
	for _, r := range x {
		v := r[0]
		if !(v >= -math.MaxFloat64 && v <= math.MaxFloat64) {
			return nil, false
		}
		if v < prev {
			asc = false
		}
		if v > prev {
			desc = false
		}
		prev = v
	}
	if asc || desc {
		return nil, true
	}

	// Estimate the occupied range from evenly spaced samples. Outliers
	// go into the end buckets. Each bucket is sorted exactly, so the
	// estimate affects cost only. Scratch is the zeroed output buffer.
	n := len(x)
	low, high := x[n/2][0], x[n/2][0]
	for i := n / 128; i < n; i += max(1, n/64) {
		v := x[i][0]
		low, high = min(low, v), max(high, v)
	}
	count := n / 2
	scale := float64(count) / (high - low)
	if math.IsInf(scale, 0) {
		scale = 0
	}
	bin := func(v float64) int {
		if v <= low || scale == 0 {
			return 0
		}
		if v >= high {
			return count - 1
		}
		return min(count-1, int((v-low)*scale))
	}
	starts := scratch[:count+1]
	for _, r := range x {
		starts[bin(r[0])]++
	}
	for i := 1; i < len(starts); i++ {
		starts[i] += starts[i-1]
	}
	order := make([]int, n)
	for i, r := range x {
		b := bin(r[0])
		starts[b]--
		order[starts[b]] = i
	}
	for b := range count {
		a := order[starts[b]:starts[b+1]]
		if len(a) > 16 {
			slices.SortFunc(a, func(i, j int) int { return cmp.Compare(x[i][0], x[j][0]) })
			continue
		}
		for i := 1; i < len(a); i++ {
			v := a[i]
			j := i
			for j > 0 && x[v][0] < x[a[j-1]][0] {
				a[j] = a[j-1]
				j--
			}
			a[j] = v
		}
	}
	return order, true
}

// The leftmost neighbor moves monotonically. Once found, only the
// minSamples-th point from that end needs checking to decide core status.
func (m *DBSCAN) fitLine(x [][]float64, labels []int) bool {
	if math.IsNaN(m.cfg.eps) {
		return false
	}
	order, ok := lineOrder(x, labels)
	if !ok {
		return false
	}
	at := func(j int) int {
		if order == nil {
			return j
		}
		return order[j]
	}
	eps := m.cfg.eps
	eps2 := eps * eps
	near := func(i, j int) bool {
		d := x[i][0] - x[j][0]
		if m.cfg.metric == DBSCANManhattan {
			return math.Abs(d) <= eps
		}
		return d*d <= eps2
	}
	lo, prev, groups, cores := 0, -1, 0, 0
	for k := range x {
		i := at(k)
		for !near(i, at(lo)) {
			lo++
		}
		last := lo + m.cfg.minSamples - 1
		if last >= len(x) || !near(i, at(last)) {
			labels[i] = DBSCANLabelNoise
			continue
		}
		m.core[i] = true
		cores++
		if prev < 0 || !near(i, prev) {
			groups++
		}
		labels[i] = groups - 1
		prev = i
	}
	if cores == 0 {
		return true
	}
	// Sorted input already discovers components in input order.
	if order != nil && groups > 1 {
		ids := make([]int, groups)
		next := 0
		for i, g := range labels {
			if g < 0 {
				continue
			}
			if ids[g] == 0 {
				next++
				ids[g] = next
			}
			labels[i] = ids[g] - 1
		}
	}
	if cores == len(x) {
		return true
	}
	// Between consecutive cores only those two cores can decide border
	// membership. If both reach a point the earlier component wins.
	prev = -1
	start := 0
	for k := 0; k <= len(x); k++ {
		next := -1
		if k < len(x) {
			next = at(k)
			if !m.core[next] {
				continue
			}
		}
		for j := start; j < k; j++ {
			i := at(j)
			if prev >= 0 && near(i, prev) {
				labels[i] = labels[prev]
			}
			if next >= 0 && (labels[i] < 0 || labels[next] < labels[i]) && near(i, next) {
				labels[i] = labels[next]
			}
		}
		start = k + 1
		prev = next
	}
	return true
}
