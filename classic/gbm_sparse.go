package classic

import (
	"math"
	"sort"
)

// Keep the nonzero part of the radix ordering across boosting rounds.
// Rows stay in input order within each node, so restoring the implicit
// zeros for a competitive column also restores its summation order.
type sparseBoost struct {
	gains                    []float64
	cfg                      gbmConfig
	order                    sparseRegressionTree
	master, work, tmp        []cartEntry
	rows, first, firstMaster []int
	candidates               []regressionCandidate
	y, contrib               []float64
	full                     bool
}

func newSparseBoost(c gbmConfig, x [][]float64, csr CSR) *sparseBoost {
	n := len(csr.RowPtr) - 1
	data := orderedCartEntries(csr)
	r := sparseRegressionTree{
		cartBuilder: &cartBuilder{x: x, part: make([]int, n), goLeft: make([]uint8, n)},
		order:       make([]cartEntry, n),
	}
	if x == nil {
		if n < gbmRadixCutoff {
			r.tiny = &csr
		} else {
			r.negative = csrNegativeZeros(csr)
		}
	}
	rows := allIndices(n)
	first := make([]int, n)
	end := 0
	for end < len(data) && data[end].feature == 0 {
		end++
	}
	for i, e := range r.ordered(rows, data[:end], 0) {
		first[i] = int(e.row)
	}
	return &sparseBoost{
		cfg: c, order: r, master: data,
		work: make([]cartEntry, len(data)), tmp: make([]cartEntry, len(data)),
		rows: rows, first: make([]int, n), firstMaster: first, contrib: make([]float64, n),
	}
}

func (b *sparseBoost) lastContrib() []float64 { return b.contrib }

func (b *sparseBoost) grow(y []float64, idx []int) *gbmTree {
	b.y = y
	b.full = len(idx) == len(b.rows)
	data := b.master
	if b.full {
		for i := range b.rows {
			b.rows[i] = i
		}
		copy(b.first, b.firstMaster)
	} else {
		selected := b.order.goLeft
		clear(selected)
		for _, i := range idx {
			selected[i] = 1
		}
		row, first := 0, 0
		for i, j := range b.firstMaster {
			if selected[i] != 0 {
				b.rows[row] = i
				row++
			}
			if selected[j] != 0 {
				b.first[first] = j
				first++
			}
		}
		data = b.work[:0]
		for _, e := range b.master {
			if selected[e.row] != 0 {
				data = append(data, e)
			}
		}
	}
	return &gbmTree{root: b.node(b.rows[:len(idx)], b.first[:len(idx)], data, 0)}
}

func (b *sparseBoost) node(rows, first []int, data []cartEntry, depth int) *gbmNode {
	var total, peak float64
	for _, i := range first {
		v := b.y[i]
		total += v
		peak = max(peak, math.Abs(v))
	}
	n := len(rows)
	if depth < b.cfg.maxDepth && n >= 2*b.cfg.minSamplesLeaf {
		best := b.split(rows, data, total, peak)
		if best.gain > 0 {
			mask := b.order.goLeft
			// The missing entries all take the same branch. The stored
			// entries for this feature are adjacent even in child nodes.
			var zeroLeft uint8
			if best.threshold >= 0 {
				zeroLeft = 1
			}
			for _, i := range rows {
				mask[i] = zeroLeft
			}
			start := sort.Search(len(data), func(i int) bool { return int(data[i].feature) >= best.feature })
			for _, e := range data[start:] {
				if int(e.feature) != best.feature {
					break
				}
				mask[e.row] = 0
				if e.value <= best.threshold {
					mask[e.row] = 1
				}
			}
			mid := b.partition(rows)
			b.partition(first)
			var left, right []cartEntry
			if depth+1 < b.cfg.maxDepth && max(mid, n-mid) >= 2*b.cfg.minSamplesLeaf {
				// The master list is immutable. Deeper splits compact the
				// left child into the consumed prefix of their own range.
				dst := data
				if depth == 0 && b.full {
					dst = b.work
				}
				l, r := 0, 0
				for _, e := range data {
					if mask[e.row] != 0 {
						dst[l] = e
						l++
					} else {
						b.tmp[r] = e
						r++
					}
				}
				copy(dst[l:], b.tmp[:r])
				left, right = dst[:l], dst[l:l+r]
			}
			return &gbmNode{feature: best.feature, threshold: best.threshold,
				left:  b.node(rows[:mid], first[:mid], left, depth+1),
				right: b.node(rows[mid:], first[mid:], right, depth+1)}
		}
	}
	value := total / float64(n)
	if b.cfg.newton {
		value = gbmNewtonLeaf(b.y, first)
	}
	if b.full {
		for _, i := range first {
			b.contrib[i] = value
		}
	}
	return &gbmNode{leaf: true, value: value}
}

func (b *sparseBoost) partition(ids []int) int {
	l, r := 0, 0
	for _, i := range ids {
		ids[l], b.order.part[r] = i, i
		side := int(b.order.goLeft[i])
		l += side
		r += 1 - side
	}
	copy(ids[l:], b.order.part[:r])
	return l
}

func sparseBoostColumn(data []cartEntry) []cartEntry {
	end := 1
	for end < len(data) && data[end].feature == data[0].feature {
		end++
	}
	return data[:end]
}

func (b *sparseBoost) split(ids []int, data []cartEntry, total, peak float64) gbmSplit {
	var best gbmSplit
	if peak == 0 {
		return best
	}
	n := len(ids)
	m := float64(n)
	// Every feature has the same ordered residual sequence in a
	// constant node. Compute each possible cut once. Rounded gains
	// can still be nonzero, so the dense builder need not stop here.
	if peak < 1e120 && b.constant(ids) {
		return b.constantSplit(ids, data, total)
	}
	// As in the ordinal grower, allow 256 eps n² peak for the
	// difference between ordered and reverse sums and the gain
	// arithmetic, then scale by n for the numerator below.
	slack := m * m * m * max(peak, 1e-120) * 0x1p-44
	screen := peak < 1e120 && n <= 1<<24
	// Bound the gain of every cut in a short column at once.
	// For k entries on the nonzero side, |n*S-k*T| <= k*(n*peak+|T|).
	// Including slack for k>=1, the bound scales as k/(n-k).
	scale := m*peak + math.Abs(total) + slack
	scale *= scale
	var limit float64
	candidates := b.candidates[:0]
	for len(data) > 0 {
		col := sparseBoostColumn(data)
		end := len(col)
		data = data[end:]
		if end < b.cfg.minSamplesLeaf {
			continue
		}
		if !screen {
			best = b.exact(ids, col, total, best)
			continue
		}
		if scale*float64(end) < limit*float64(n-end) {
			continue
		}
		upper, lower := b.bound(col, n, total, slack)
		if upper == 0 || upper < limit {
			continue
		}
		if lower >= 0x1p-900 && lower <= 0x1p900 {
			limit = max(limit, lower*(1-0x1p-40))
		}
		candidates = append(candidates, regressionCandidate{col, upper})
	}
	b.candidates = candidates
	for _, c := range candidates {
		if c.estimate >= limit {
			best = b.exact(ids, c.col, total, best)
		}
	}
	return best
}

// For each cut, at least one side contains only stored entries.
// Its sum bounds n times the gain via (n*sum-count*total)^2/(L*R).
// The cut giving the largest upper bound also supplies a lower
// bound for pruning other features. Only exact replays choose a split.
func (b *sparseBoost) bound(col []cartEntry, n int, total, slack float64) (float64, float64) {
	var num, raw float64
	denom := 1.
	for side := 0; side < 2; side++ {
		if side == 1 && len(col) == n {
			break
		}
		var sum float64
		for h := 0; h < len(col) && h < n-b.cfg.minSamplesLeaf; h++ {
			i := h
			if side == 1 {
				i = len(col) - 1 - h
			}
			e := col[i]
			if len(col) < n && (e.value > 0) != (side == 1) {
				break
			}
			sum += b.y[e.row]
			k := h + 1
			if k < b.cfg.minSamplesLeaf {
				continue
			}
			if side == 0 && i+1 < len(col) && col[i+1].value == e.value || side == 1 && i > 0 && col[i-1].value == e.value {
				continue
			}
			delta := math.Abs(float64(n)*sum - float64(k)*total)
			gap := delta + slack
			factor := float64(k) * float64(n-k)
			if gap*gap*denom > num*factor {
				num, denom, raw = gap*gap, factor, delta
			}
		}
	}
	low := max(0., raw-slack)
	return num / denom, low * low / denom
}

func (b *sparseBoost) exact(ids []int, col []cartEntry, total float64, best gbmSplit) gbmSplit {
	f := col[0].feature
	ordered := b.order.ordered(ids, col, f)
	n := len(ids)
	var sum float64
	for left := 1; left <= n-b.cfg.minSamplesLeaf; left++ {
		a, z := ordered[left-1], ordered[left]
		sum += b.y[a.row]
		if left < b.cfg.minSamplesLeaf || a.value == z.value {
			continue
		}
		l, r := float64(left), float64(n-left)
		diff := sum/l - (total-sum)/r
		gain := l * r / float64(n) * diff * diff
		if gain > best.gain {
			best = gbmSplit{int(f), (a.value + z.value) / 2, gain}
		}
	}
	return best
}

func (b *sparseBoost) constant(ids []int) bool {
	v := b.y[ids[0]]
	for _, id := range ids[1:] {
		if b.y[id] != v {
			return false
		}
	}
	return true
}

func (b *sparseBoost) constantSplit(ids []int, data []cartEntry, total float64) gbmSplit {
	n := len(ids)
	b.gains = grownTo(b.gains, n)
	var sum, highest float64
	for p := 1; p <= n-b.cfg.minSamplesLeaf; p++ {
		sum += b.y[ids[p-1]]
		if p < b.cfg.minSamplesLeaf {
			continue
		}
		l, r := float64(p), float64(n-p)
		diff := sum/l - (total-sum)/r
		gain := l * r / float64(n) * diff * diff
		b.gains[p] = gain
		highest = max(highest, gain)
	}
	var best gbmSplit
	if highest == 0 {
		return best
	}
	for len(data) > 0 {
		col := sparseBoostColumn(data)
		end := len(col)
		data = data[end:]
		// Insert the implicit zeros as a single run between signs.
		left := 0
		prev := 0.
		missing := n - end
		for _, e := range col {
			if missing > 0 && e.value > 0 {
				if left >= b.cfg.minSamplesLeaf && n-left >= b.cfg.minSamplesLeaf && b.gains[left] > best.gain {
					best = gbmSplit{int(e.feature), prev / 2, b.gains[left]}
				}
				left += missing
				missing = 0
				prev = 0
			}
			if left >= b.cfg.minSamplesLeaf && n-left >= b.cfg.minSamplesLeaf && prev != e.value && b.gains[left] > best.gain {
				best = gbmSplit{int(e.feature), (prev + e.value) / 2, b.gains[left]}
			}
			prev = e.value
			left++
		}
		if missing >= b.cfg.minSamplesLeaf && left >= b.cfg.minSamplesLeaf && b.gains[left] > best.gain {
			best = gbmSplit{int(col[0].feature), prev / 2, b.gains[left]}
		}
		if best.gain == highest {
			break
		}
	}
	return best
}
