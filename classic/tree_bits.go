package classic

import (
	"math"
	"math/bits"
)

// Binary features have a single possible threshold. Each tree in a
// forest can read the original packed rows through its bootstrap sample.
type cartBits struct {
	codes   []uint64
	words   int
	labels  []int
	columns [][]uint32
	avg     int
}

func newCartBits(x [][]float64, classes int) *cartBits {
	// Gini's running squared counts and direct sums agree exactly here.
	// Bound the size of one all-feature histogram as well.
	if len(x) > 1<<26 || classes < 2 || classes > 64 || len(x[0]) > (1<<16)/classes {
		return nil
	}
	codes := packBinaryRows(x)
	if codes == nil {
		return nil
	}
	return &cartBits{codes: codes, words: len(codes) / len(x)}
}

// A sparse forest can reuse the same feature lists across all trees.
// The node's bootstrap multiplicities determine which rows contribute.
func (p *cartBits) indexSparse(y []int, d int) {
	n := len(y)
	active := 0
	for _, word := range p.codes {
		active += bits.OnesCount64(word)
	}
	if active > n*d/8 || active > 8<<20 {
		return
	}
	counts := make([]int, d)
	for i, word := range p.codes {
		for ; word != 0; word &= word - 1 {
			counts[(i%p.words)*64+bits.TrailingZeros64(word)]++
		}
	}
	p.labels = y
	p.avg = active / d
	p.columns = make([][]uint32, d)
	data := make([]uint32, active)
	for f, count := range counts {
		p.columns[f] = data[:0:count]
		data = data[count:]
	}
	for i := range n {
		for j, word := range p.codes[i*p.words:][:p.words] {
			for ; word != 0; word &= word - 1 {
				f := j*64 + bits.TrailingZeros64(word)
				p.columns[f] = append(p.columns[f], uint32(i))
			}
		}
	}
}

// Count ones by feature and class. Zeros are the node totals minus
// these counts, including every repeated bootstrap position.
func (b *cartBuilder) countBits(hist []int, idx []int) {
	p := b.binary
	for _, i := range idx {
		row := i
		if b.sample != nil {
			row = b.sample[i]
		}
		class := b.yi[i]
		for j, word := range p.codes[row*p.words:][:p.words] {
			for ; word != 0; word &= word - 1 {
				f := j*64 + bits.TrailingZeros64(word)
				hist[f*b.nClasses+class]++
			}
		}
	}
}

func (b *cartBuilder) bitCost(right []int, n int) float64 {
	nr := 0
	for _, v := range right {
		nr += v
	}
	nl := n - nr
	if min(nl, nr) < b.cfg.minSamplesLeaf {
		return math.Inf(1)
	}
	if b.cfg.criterion == Entropy {
		return b.weightedImpurityClfComp(right, b.totCnt, nl) + b.weightedImpurityClf(right, nr)
	}
	// Keep both products in the same expression as the sorted sweep.
	// Separately rounding them can change the winner on near ties.
	var ls, rs float64
	for i, v := range right {
		a, c := float64(b.totCnt[i]-v), float64(v)
		ls += a * a
		rs += c * c
	}
	pf, nrf := float64(nl), float64(nr)
	return pf*(1-ls/(pf*pf)) + nrf*(1-rs/(nrf*nrf))
}

// Subsampled forests only need counts for the selected features.
// Keep candidateFeatures in charge of RNG consumption and tie order.
func (b *cartBuilder) bestBitSubset(idx []int) (int, float64, bool) {
	p := b.binary
	best, cost := -1, math.Inf(1)
	feats := b.candidateFeatures(len(b.x[0]))
	sparse := p.columns != nil && len(idx) > max(32, p.avg) && len(feats) >= 4
	if sparse {
		for _, i := range idx {
			b.sortBuf[b.sample[i]]++
		}
	}
	for _, f := range feats {
		right := b.leftCnt
		clear(right)
		if sparse && len(p.columns[f]) < len(idx) {
			for _, i := range p.columns[f] {
				right[p.labels[i]] += b.sortBuf[i]
			}
		} else {
			word, shift := f/64, uint(f%64)
			for _, i := range idx {
				right[b.yi[i]] += int(p.codes[b.sample[i]*p.words+word] >> shift & 1)
			}
		}
		if v := b.bitCost(right, len(idx)); v < cost {
			best, cost = f, v
			if b.optimalGini(cost, len(idx)) {
				break
			}
		}
	}
	if sparse {
		for _, i := range idx {
			b.sortBuf[b.sample[i]] = 0
		}
	}
	return best, .5, best >= 0
}

// For all-feature classification keep one histogram per pending larger
// child. Descending into the smaller child first bounds the number of
// live histograms by the logarithm of the row count.
func (b *cartBuilder) buildBits(n, d int) *cartNode {
	b.totCnt = make([]int, b.nClasses)
	b.radixTmpI = make([]int, n)
	b.buildCLogC(n)
	idx := allIndices(n)
	hist := make([]int, d*b.nClasses)
	b.countBits(hist, idx)
	return b.growBits(idx, 0, hist, make([][]int, bits.Len(uint(n))))
}

func (b *cartBuilder) growBits(idx []int, depth int, hist []int, pool [][]int) *cartNode {
	node := b.newNode()
	class, imp := b.classifyCounts(idx)
	node.predClass = class
	n := len(idx)
	if b.stop(n, depth, imp) {
		node.predClass = b.leafClass(class, n)
		return node
	}
	best, cost := -1, math.Inf(1)
	for f := range len(b.x[0]) {
		if v := b.bitCost(hist[f*b.nClasses:][:b.nClasses], n); v < cost {
			best, cost = f, v
			if b.optimalGini(cost, n) {
				break
			}
		}
	}
	if best < 0 {
		node.predClass = b.leafClass(class, n)
		return node
	}
	node.leaf, node.feature, node.threshold = false, best, .5
	mid := b.partitionIdx(idx, best, .5)
	small, large := idx[:mid], idx[mid:]
	if len(small) > len(large) {
		small, large = large, small
	}
	if pool[0] == nil {
		pool[0] = make([]int, len(hist))
	}
	child := pool[0]
	clear(child)
	b.countBits(child, small)
	for j, v := range child {
		hist[j] -= v
	}
	a := b.growBits(small, depth+1, child, pool[1:])
	c := b.growBits(large, depth+1, hist, pool)
	if mid > n-mid {
		a, c = c, a
	}
	node.left, node.right = a, c
	return node
}
