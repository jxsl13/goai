package classic

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR grows a classification tree from compressed sparse rows.
// Missing entries are zero. Neither x nor y is retained. The model
// accepts both dense and compressed queries. FitCSR supports up to
// 2^26 rows (exact integer Gini sums) and 2^32-1 features.
func (m *DecisionTreeClassifier) FitCSR(x CSR, y []int) error {
	if len(y) == 0 || len(x.RowPtr)-1 != len(y) || x.Cols < 1 || uint64(x.Cols) > math.MaxUint32 || len(y) > 1<<26 {
		return fmt.Errorf("classic: invalid CSR classification tree dimensions")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	if len(x.Values)/len(y) == x.Cols {
		rows := make([][]float64, len(y))
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.Fit(rows, y)
	}
	classes, indices := encodeLabels(y)
	b := cartBuilder{yi: indices, nClasses: len(classes), cfg: m.cfg}
	m.root = b.buildSparseTree(x)
	m.nodes, m.levels = cartLayout(m.root, true)
	m.classes, m.nFeature = classes, x.Cols
	return nil
}

// PredictCSR predicts class labels for compressed sparse queries.
func (m *DecisionTreeClassifier) PredictCSR(x CSR) ([]int, error) {
	if m.root == nil || x.Cols != m.nFeature {
		return nil, fmt.Errorf("classic: classification tree needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	out := make([]int, len(x.RowPtr)-1)
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			node := m.root.sparseLeaf(x.row(i))
			out[i] = m.classes[node.predClass]
		}
	}
	if cartSerial(len(out), m.levels-1) {
		work(0, len(out))
	} else {
		parallel.Rows(len(out), work)
	}
	return out, nil
}

// Entries are ordered first by feature, then by value. Within equal
// values only integer class counts matter. Each stable partition keeps
// the two child streams ordered and drops their empty columns for free.
type cartEntry struct {
	value        float64
	row, feature uint32
}

func cartEntries(x CSR) []cartEntry {
	data := make([]cartEntry, len(x.Values))
	// Avoid allocating an offset for every possible column on inputs
	// whose width dwarfs the number of observations.
	if x.Cols > 4*len(data)+1024 {
		data = data[:0]
		for i := range len(x.RowPtr) - 1 {
			q := x.row(i)
			for h, j := range q.cols {
				if q.vals[h] != 0 {
					data = append(data, cartEntry{q.vals[h], uint32(i), uint32(j)})
				}
			}
		}
		slices.SortFunc(data, func(a, b cartEntry) int {
			if a.feature != b.feature {
				return cmp.Compare(a.feature, b.feature)
			}
			return cmp.Compare(a.value, b.value)
		})
		return data
	}
	offsets := make([]int, x.Cols+1)
	for _, f := range x.ColInd {
		offsets[f+1]++
	}
	for i := range x.Cols {
		offsets[i+1] += offsets[i]
	}
	for i := len(x.RowPtr) - 2; i >= 0; i-- {
		q := x.row(i)
		for h, f := range q.cols {
			offsets[f+1]--
			data[offsets[f+1]] = cartEntry{q.vals[h], uint32(i), uint32(f)}
		}
	}
	starts := offsets[1:]
	sortCols := func(lo, hi int) {
		for f := lo; f < hi; f++ {
			end := len(data)
			if f+1 < len(starts) {
				end = starts[f+1]
			}
			slices.SortFunc(data[starts[f]:end], func(a, b cartEntry) int { return cmp.Compare(a.value, b.value) })
		}
	}
	if len(data) >= 4096 {
		parallel.Rows(x.Cols, sortCols)
	} else {
		sortCols(0, x.Cols)
	}
	return slices.DeleteFunc(data, func(e cartEntry) bool { return e.value == 0 })
}

func (b *cartBuilder) buildSparseTree(x CSR) *cartNode {
	n := len(b.yi)
	b.totCnt = make([]int, b.nClasses)
	b.leftCnt = make([]int, b.nClasses)
	b.goLeft = make([]uint8, n)
	b.buildCLogC(n)
	data := cartEntries(x)
	return b.growSparseTree(allIndices(n), data, make([]cartEntry, len(data)), 0)
}

type cartSparseSplit struct {
	cost, threshold float64
	col             []cartEntry
	cut             int
}

func (b *cartBuilder) sparseBounds(n int, imp float64) (lower, gainPerRow, totalSq float64) {
	// One child contains no implicit zeros, so it has at most as
	// many rows as the column has entries. For a split of sizes l,r
	// Gini gain is l*r/n times the squared distance between the two
	// class distributions, bounded by 2*min(l,r). Entropy gain is
	// bounded by split entropy, at most min(l,r)*(1+log(n)).
	// Leave slack for rounding in the ordered class sums.
	nf := float64(n)
	gainPerRow = 2.
	margin := 0x1p-42 * nf
	if b.cfg.criterion == Entropy {
		gainPerRow = 1 + math.Log(nf)
		margin *= b.clogc[n]
	}
	lower = nf*imp - margin
	for _, v := range b.totCnt {
		totalSq += float64(v) * float64(v)
	}
	return
}

func (b *cartBuilder) growSparseTree(idx []int, data, tmp []cartEntry, depth int) *cartNode {
	node := b.newNode()
	n := len(idx)
	pred, imp := b.classifyCounts(idx)
	node.predClass = pred
	if b.stop(n, depth, imp) {
		return node
	}
	lower, gainPerRow, totalSq := b.sparseBounds(n, imp)
	best := cartSparseSplit{cost: math.Inf(1)}
	for rest := data; len(rest) > 0; {
		end := 1
		for end < len(rest) && rest[end].feature == rest[0].feature {
			end++
		}
		if end >= b.cfg.minSamplesLeaf && lower-float64(end)*gainPerRow <= best.cost {
			b.sweepSparse(rest[:end], n, totalSq, &best, nil, end)
		}
		if b.optimalGini(best.cost, n) {
			break
		}
		rest = rest[end:]
	}
	if best.col == nil {
		return node
	}
	node.leaf = false
	node.feature = int(best.col[0].feature)
	node.threshold = best.threshold

	// Initialize all missing values at once, then override stored rows.
	var zeroLeft uint8
	if best.threshold >= 0 {
		zeroLeft = 1
	}
	for _, i := range idx {
		b.goLeft[i] = zeroLeft
	}
	for _, e := range best.col {
		b.goLeft[e.row] = 0
		if e.value <= best.threshold {
			b.goLeft[e.row] = 1
		}
	}
	mid := 0
	for h, i := range idx {
		if b.goLeft[i] != 0 {
			idx[mid], idx[h] = i, idx[mid]
			mid++
		}
	}
	left, right := 0, 0
	if (b.cfg.maxDepth < 0 || depth+1 < b.cfg.maxDepth) && max(mid, n-mid) >= max(2*b.cfg.minSamplesLeaf, b.cfg.minSamplesSplit) {
		for _, e := range data {
			if b.goLeft[e.row] != 0 {
				data[left] = e
				left++
			} else {
				tmp[right] = e
				right++
			}
		}
		copy(data[left:], tmp[:right])
	}
	node.left = b.growSparseTree(idx[:mid], data[:left], tmp, depth+1)
	node.right = b.growSparseTree(idx[mid:], data[left:left+right], tmp, depth+1)
	return node
}

// Sweep negative entries from the left and positive entries from the
// right. This skips the entire zero run. A column with no missing
// values uses one forward sweep, including the cut across zero.
func (b *cartBuilder) sweepSparse(col []cartEntry, n int, totalSq float64, best *cartSparseSplit, weights []int, stored int) {
	minLeaf := max(1, b.cfg.minSamplesLeaf)
	for side := 0; side < 2; side++ {
		reverse := side == 1
		if reverse && (stored == n || col[len(col)-1].value < 0) {
			return
		}
		clear(b.leftCnt)
		small, large := 0., totalSq
		p := 0
		for h := 0; h < len(col) && p < n-minLeaf; h++ {
			i := h
			if reverse {
				i = len(col) - 1 - h
			}
			e := col[i]
			if stored < n && (e.value > 0) != reverse {
				break
			}
			c := b.yi[e.row]
			old := b.leftCnt[c]
			// All copies have the same value and cannot be split. Update
			// the integer squared counts for the whole run at once.
			w := 1
			if weights != nil {
				w = weights[e.row]
			}
			p += w
			if p > n-minLeaf {
				break
			}
			small += float64(w) * float64(2*old+w)
			large += float64(w) * float64(w-2*(b.totCnt[c]-old))
			b.leftCnt[c] += w
			if p < minLeaf {
				continue
			}
			a, z := e.value, 0.
			if reverse {
				z, a = a, 0
				if i > 0 && col[i-1].value > 0 {
					a = col[i-1].value
				}
			} else if i+1 < len(col) && (stored == n || col[i+1].value < 0) {
				z = col[i+1].value
			}
			if z-a <= featureThreshold {
				continue
			}
			var cost float64
			if b.cfg.criterion == Entropy {
				cost = b.weightedImpurityClf(b.leftCnt, p) + b.weightedImpurityClfComp(b.leftCnt, b.totCnt, n-p)
			} else {
				nf, nr := float64(p), float64(n-p)
				// Keep the left term first even when scanning from the right.
				// A fused multiply-add can otherwise round a tie differently.
				if reverse {
					cost = float64(nr*(1-large/(nr*nr))) + nf*(1-small/(nf*nf))
				} else {
					cost = float64(nf*(1-small/(nf*nf))) + nr*(1-large/(nr*nr))
				}
			}
			cut := p
			if reverse {
				cut = n - p
			}
			// The dense sweep visits cuts in ascending order. Restore that
			// priority when the right-to-left half encounters equal costs.
			if cost < best.cost || (cost == best.cost && best.col != nil && best.col[0].feature == e.feature && cut < best.cut) {
				thr := (a + z) / 2
				if thr == z || math.IsInf(thr, 0) {
					thr = a
				}
				*best = cartSparseSplit{cost, thr, col, cut}
			}
		}
	}
}

func (node *cartNode) sparseLeaf(q csrRow) *cartNode {
	for !node.leaf {
		var value float64
		if j, ok := slices.BinarySearch(q.cols, node.feature); ok {
			value = q.vals[j]
		}
		if value <= node.threshold {
			node = node.left
		} else {
			node = node.right
		}
	}
	return node
}
