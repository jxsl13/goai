package classic

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Exact boosting on byte-valued features. Histograms bound the gain
// of each feature. Only stable, ordered reductions choose a split.
type ordinalGrower struct {
	values []float64
	rank   [256]uint16
	*orderedGrower
	counts  [256]int
	scratch []float64
	upper   []float64
	slack   float64
	side    []uint8
}

func newOrdinalGrower(c gbmConfig, x [][]float64, n, d int) *ordinalGrower {
	if n < gbmRadixCutoff || n > 1<<24 || d < 16 || d > (1<<16)/3 || c.maxDepth < 1 || c.maxDepth > 8 {
		return nil
	}
	var used [256]bool
	for _, row := range x {
		for _, v := range row {
			if math.Signbit(v) || v > 255 || float64(uint8(v)) != v {
				return nil
			}
			used[uint8(v)] = true
		}
	}
	// Compress gaps while retaining the original values for midpoints.
	b := &ordinalGrower{}
	for v, seen := range used {
		if seen {
			b.values = append(b.values, float64(v))
		}
		if len(b.values) > 0 {
			b.rank[v] = uint16(len(b.values) - 1)
		}
	}
	levels := len(b.values)
	if levels < 3 || d*levels > 1<<16 {
		return nil
	}
	codes := make([]uint16, n*d)
	edges := make([][]float64, d)
	for f := range edges {
		edges[f] = b.values[:levels-1]
	}
	b.orderedGrower = newOrderedGrower(c, n, d, codes, edges, levels, c.maxDepth)
	b.scratch = make([]float64, n)
	b.upper = make([]float64, d)
	b.side = make([]uint8, n)
	for i, r := range x {
		row := codes[i*d:][:d]
		for f, v := range r {
			row[f] = uint16(f*levels) + b.rank[uint8(v)]
			b.hist[0][row[f]].rootCount++
		}
	}
	return b
}

func (b *ordinalGrower) grow(y []float64, idx []int) *gbmTree {
	ids := b.samples(y, idx)
	b.canonical = b.wantContrib
	var peak float64
	for _, i := range ids {
		peak = max(peak, math.Abs(y[i]))
	}
	// With N <= 2^24, a sum of at most N terms incurs absolute
	// error below 2 eps N² peak (eps = 2^-52). A child histogram
	// uses at most eight such sums or differences, followed by at
	// most N prefix additions. Allow 256 eps N² peak for both
	// the histogram and ordered reductions and the gain arithmetic.
	// Floor the scale for underflow. Disable screening on extreme data.
	n := float64(len(ids))
	b.slack = n * n * max(peak, 1e-120) * 0x1p-44
	if !(peak < 1e120) {
		b.slack = math.Inf(1)
	}
	b.buildHist(ids, 0)
	// The exact builder reads totals and Newton leaves in first-feature order.
	order := b.ordered[:len(ids)]
	pos := b.counts[:b.nbins]
	offset := 0
	for j, bin := range b.hist[0][:b.nbins] {
		pos[j] = offset
		offset += int(bin.cnt)
	}
	for _, i := range ids {
		v := b.binned[i*b.d]
		order[pos[v]] = i
		pos[v]++
	}
	return &gbmTree{root: b.node(ids, order, 0, 0)}
}

func (b *ordinalGrower) node(ids, order []int, depth, buf int) *gbmNode {
	n := len(ids)
	var total float64
	for _, i := range order {
		total += b.y[i]
	}
	if depth < b.maxDepth && n >= 2*b.minLeaf {
		best := b.split(ids, total, b.hist[buf])
		if best.gain > 0 {
			// Maintain both sample order and first-feature order. The
			// smaller subtree borrows the next histogram until it returns.
			l, r := 0, 0
			cut := best.feature*b.nbins + int(b.rank[uint8(best.threshold)])
			for _, i := range ids {
				side := 0
				if int(b.binned[i*b.d+best.feature]) > cut {
					side = 1
				}
				b.side[i] = uint8(side)
				ids[l], b.right[r] = i, i
				l += 1 - side
				r += side
			}
			copy(ids[l:], b.right[:r])
			left, right := 0, 0
			for _, i := range order {
				side := int(b.side[i])
				order[left], b.right[right] = i, i
				left += 1 - side
				right += side
			}
			copy(order[l:], b.right[:r])
			node := &gbmNode{feature: best.feature, threshold: best.threshold}
			small, large := ids[:l], ids[l:]
			smallOrder, largeOrder := order[:l], order[l:]
			if l > r {
				small, large = large, small
				smallOrder, largeOrder = largeOrder, smallOrder
			}
			if depth+1 < b.maxDepth && len(large) >= 2*b.minLeaf {
				b.buildHist(small, buf+1)
				b.subHist(buf, buf+1, b.d)
			}
			leftNode := b.node(small, smallOrder, depth+1, buf+1)
			rightNode := b.node(large, largeOrder, depth+1, buf)
			if l > r {
				leftNode, rightNode = rightNode, leftNode
			}
			node.left, node.right = leftNode, rightNode
			return node
		}
	}
	return b.leafNode(order, total/float64(n))
}

// Evaluate the most promising feature first, then check every feature
// whose bound can reach that exact gain, including earlier ties.
func (b *ordinalGrower) split(ids []int, total float64, h []histBin) gbmSplit {
	n := len(ids)
	m := float64(n)
	slack := m * b.slack
	top := -1
	var highest float64
	if !math.IsInf(slack, 1) {
		if b.d*b.nbins >= 8192 && runtime.GOMAXPROCS(0) > 1 {
			parallel.Rows(b.d, func(lo, hi int) { b.bounds(h, n, total, slack, lo, hi) })
		} else {
			b.bounds(h, n, total, slack, 0, b.d)
		}
		for f := range b.d {
			if b.upper[f] > highest {
				top, highest = f, b.upper[f]
			}
		}
	}
	var best gbmSplit
	if top >= 0 {
		best = b.exact(ids, top, h[top*b.nbins:][:b.nbins], total, best)
	}
	var limit float64
	if best.gain >= 0x1p-900 && best.gain <= 0x1p900 {
		limit = best.gain * m * (1 - 0x1p-40)
	}
	for f := range b.d {
		if f == top || (top >= 0 && b.upper[f] < limit) {
			continue
		}
		best = b.exact(ids, f, h[f*b.nbins:][:b.nbins], total, best)
	}
	return best
}

// Stable counting sort restores the radix order among equal values.
// A threshold lies halfway between adjacent values present in this node.
func (b *ordinalGrower) exact(ids []int, f int, bins []histBin, total float64, best gbmSplit) gbmSplit {
	pos := b.counts[:b.nbins]
	off := 0
	for j, v := range bins {
		pos[j] = off
		off += int(v.cnt)
	}
	for _, i := range ids {
		j := int(b.binned[i*b.d+f]) - f*b.nbins
		b.scratch[pos[j]] = b.y[i]
		pos[j]++
	}
	var sum float64
	nl, prev := 0, 0
	for j, end := range pos {
		if end == nl {
			continue
		}
		nr := len(ids) - nl
		if nr < b.minLeaf {
			break
		}
		if nl >= b.minLeaf {
			diff := sum/float64(nl) - (total-sum)/float64(nr)
			gain := float64(nl) * float64(nr) / float64(len(ids)) * diff * diff
			if gain > best.gain || (gain > 0 && gain == best.gain && f < best.feature) {
				best = gbmSplit{f, (b.values[prev] + b.values[j]) / 2, gain}
			}
		}
		for _, v := range b.scratch[nl:end] {
			sum += v
		}
		nl, prev = end, j
	}
	return best
}

// For left count L, right count R, prefix S and total T, n times
// the gain is (n*S-L*T)²/(L*R). Apply the rounding allowance on
// the numerator before squaring and compare ratios by cross product.
// The limits on N and peak keep these intermediate products finite.
func (b *ordinalGrower) bounds(h []histBin, n int, total, slack float64, lo, hi int) {
	m := float64(n)
	for f := lo; f < hi; f++ {
		bins := h[f*b.nbins:][:b.nbins]
		var sum, num float64
		denom := 1.0
		nl := 0
		for _, v := range bins {
			if v.cnt == 0 {
				continue
			}
			sum += v.sum
			nl += int(v.cnt)
			if n-nl < b.minLeaf {
				break
			}
			if nl < b.minLeaf {
				continue
			}
			gap := math.Abs(sum*m-total*float64(nl)) + slack
			factor := float64(nl) * float64(n-nl)
			if gap*gap*denom > num*factor {
				num, denom = gap*gap, factor
			}
		}
		b.upper[f] = num / denom
	}
}
