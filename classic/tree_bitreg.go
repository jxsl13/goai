package classic

import (
	"math"
	"math/bits"
)

// Binary regressors must keep the original target reduction order.
// Radix sorting visits negative zero before positive zero, so retain
// the sorted builder when the packed representation would lose that bit.
func regressionCodes(x [][]float64) []uint64 {
	codes := packBinaryRows(x)
	if codes == nil {
		return nil
	}
	for _, row := range x {
		for _, v := range row {
			if math.Signbit(v) {
				return nil
			}
		}
	}
	return codes
}

type regressionBin struct {
	sum   float64
	count int
}

type regressionBits struct {
	codes    []uint64
	words    int
	bins     []regressionBin
	selected []uint64
	right    []float64
}

func newRegressionBits(codes []uint64, n, d int) *regressionBits {
	if codes == nil {
		return nil
	}
	words := len(codes) / n
	return &regressionBits{codes: codes, words: words, bins: make([]regressionBin, d), selected: make([]uint64, words), right: make([]float64, n)}
}

// The all-feature builder computes leaf statistics in first-column
// order. Reproduce that stable order without reordering the node.
func (b *cartBuilder) firstColumn(idx []int) []int {
	left, right := b.part[:0], b.radixTmpI[:0]
	for _, i := range idx {
		if b.x[i][0] == 0 {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	return append(left, right...)
}

func (b *cartBuilder) bestRegressionBits(idx []int) (int, float64, bool) {
	p := b.regBits
	features := b.candidateFeatures(len(b.x[0]))
	clear(p.selected)
	for _, f := range features {
		p.selected[f/64] |= 1 << uint(f%64)
		p.bins[f] = regressionBin{}
	}
	// Estimate each split using the node totals and the one-valued
	// group. Only candidates outside the rounding allowance can lose
	// without an ordered evaluation.
	var sum, sq, peak float64
	for _, i := range idx {
		v := b.yf[i]
		sum += v
		sq += v * v
		peak = max(peak, math.Abs(v))
		id := i
		if b.sample != nil {
			id = b.sample[i]
		}
		for j, word := range p.codes[id*p.words:][:p.words] {
			for mask := word & p.selected[j]; mask != 0; mask &= mask - 1 {
				bin := &p.bins[j*64+bits.TrailingZeros64(mask)]
				bin.count++
				bin.sum += v
			}
		}
	}
	margin := regressionMargin(len(idx), peak)
	best, cost := -1, math.Inf(1)
	for _, f := range features {
		right, ones := p.bins[f].count, p.bins[f].sum
		left := len(idx) - right
		if min(left, right) < b.cfg.minSamplesLeaf {
			continue
		}
		zeros := sum - ones
		estimate := sq - zeros*zeros/float64(left) - ones*ones/float64(right)
		if estimate > cost+margin {
			continue
		}
		// Tiny sampled nodes use a comparison sort whose ordering of
		// equal values can differ from the stable radix order. Preserve
		// that ordering when computing their exact cost.
		if b.subsampled(len(b.x[0])) && len(idx) < treeRadixCutoff {
			order := b.sortBuf[:len(idx)]
			copy(order, idx)
			b.radixByFeature(order, f)
			if v, _, found := b.sweepInto(order, f, b.cfg.minSamplesLeaf, nil, nil, cost); found {
				best, cost = f, v
			}
			continue
		}
		// Continue the left sum through the right rows. Independently
		// summing the right side would change floating-point ties.
		var lSum, lSq float64
		tail := p.right[:0]
		for _, i := range idx {
			v := b.yf[i]
			if b.x[i][f] == 0 {
				lSum += v
				lSq += v * v
			} else {
				tail = append(tail, v)
			}
		}
		totSum, totSq := lSum, lSq
		for _, v := range tail {
			totSum += v
			totSq += v * v
		}
		costL := lSq - lSum*lSum/float64(left)
		costR := (totSq - lSq) - (totSum-lSum)*(totSum-lSum)/float64(right)
		if c := costL + costR; c < cost {
			best, cost = f, c
		}
	}
	return best, .5, best >= 0
}

// For n <= 2^24, a sum over any subset differs from the exact sum
// by at most 2*n²*eps*peak. Subtracting two such sums costs at most
// 8*n²*eps*peak, where eps=2^-52. This is at most half a peak.
// Squaring and dividing by the group size therefore costs less than
// 24*n²*eps*peak² per group, since the true magnitude is bounded by
// group size times peak. Allow 1024 units for both costs, square sums,
// subtraction and division. Floor the scale for underflow and disable
// screening for very large, unordered or nonfinite inputs.
func regressionMargin(n int, peak float64) float64 {
	if n > 1<<24 || !(peak < 1e140) {
		return math.Inf(1)
	}
	scale := float64(n) * max(peak, 1e-140)
	return scale * scale * 0x1p-42
}
