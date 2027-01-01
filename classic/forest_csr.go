package classic

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR trains on compressed sparse rows with implicit zeros. It
// supports up to 2^26 rows and 2^32-1 columns. Bootstrap draws and
// candidate features follow the same seeded sequence as Fit.
func (m *RandomForestClassifier) FitCSR(x CSR, y []int) error {
	if len(y) == 0 || len(x.RowPtr)-1 != len(y) || x.Cols < 1 || uint64(x.Cols) > math.MaxUint32 || len(y) > 1<<26 {
		return fmt.Errorf("classic: invalid CSR classification forest dimensions")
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
	m.trees = m.cfg.fitTrees(nil, &x, indices, nil, len(classes), x.Cols)
	m.classes, m.nFeature, m.quick = classes, x.Cols, false
	return nil
}

// PredictCSR predicts majority-vote labels for compressed sparse rows.
// Ties go to the lowest label, as in Predict.
func (m *RandomForestClassifier) PredictCSR(x CSR) ([]int, error) {
	if m.trees == nil || x.Cols != m.nFeature {
		return nil, fmt.Errorf("classic: classification forest needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	n := len(x.RowPtr) - 1
	if n > 0 && len(x.Values)/n == x.Cols {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.Predict(rows)
	}
	out := make([]int, n)
	if n >= 32 && x.Cols <= 2048 && len(m.trees.roots) >= 16 {
		blocks := (n + 31) / 32
		parallel.Rows(blocks, func(lo, hi int) { m.voteSparseTiles(x, out, lo*32, min(hi*32, n)) })
		return out, nil
	}
	work := func(lo, hi int) {
		votes := make([]int, len(m.classes))
		// Reuse a single row across trees. Keep storage independent of
		// feature width on very wide queries by looking up splits directly.
		var row []float64
		if x.Cols <= 1<<16 {
			row = make([]float64, x.Cols)
		}
		for i := lo; i < hi; i++ {
			q := x.row(i)
			if row != nil {
				for h, j := range q.cols {
					row[j] = q.vals[h]
				}
			}
			clear(votes)
			for _, root := range m.trees.roots {
				t := m.trees.nodes[root:]
				var class int
				if row != nil {
					class = int(t.predict(row))
				} else {
					p := 0
					for t[p].left != 0 {
						node := t[p]
						var v float64
						if j, ok := slices.BinarySearch(q.cols, int(node.feature)); ok {
							v = q.vals[j]
						}
						p += int(node.left)
						if v > node.value {
							p++
						}
					}
					class = int(t[p].value)
				}
				votes[class]++
				if votes[class] > len(m.trees.roots)/2 {
					break
				}
			}
			out[i] = m.classes[mostVotes(votes)]
			if row != nil {
				for _, j := range q.cols {
					row[j] = 0
				}
			}
		}
	}
	if serialForest(len(out), len(m.trees.roots)) {
		work(0, len(out))
	} else {
		parallel.Rows(len(out), work)
	}
	return out, nil
}

// Keep at most 32 rows of 2048 features per pooled tile. Only
// stored coordinates need clearing between batches or after reuse.
var forestTilePool = sync.Pool{New: func() any { return new([]float64) }}

func (m *RandomForestClassifier) voteSparseTiles(x CSR, out []int, lo, hi int) {
	buf := forestTilePool.Get().(*[]float64)
	defer forestTilePool.Put(buf)
	*buf = grownTo(*buf, 32*x.Cols)
	var rows [32][]float64
	for i := range rows {
		rows[i] = (*buf)[i*x.Cols:][:x.Cols:x.Cols]
	}
	for start := lo; start < hi; start += len(rows) {
		tile := rows[:min(len(rows), hi-start)]
		for i, row := range tile {
			q := x.row(start + i)
			for h, j := range q.cols {
				row[j] = q.vals[h]
			}
		}
		m.vote(tile, out[start:start+len(tile)])
		for i, row := range tile {
			for _, j := range x.row(start + i).cols {
				row[j] = 0
			}
		}
	}
}

// All bootstrap samples share one immutable feature order.
type forestColumns struct {
	d        int
	offsets  []int
	entries  []cartEntry
	nonempty []int
}

func newForestColumns(x CSR) *forestColumns {
	c := &forestColumns{d: x.Cols, entries: cartEntries(x)}
	if x.Cols <= 1<<20 {
		c.offsets = make([]int, x.Cols+1)
		for _, e := range c.entries {
			c.offsets[e.feature+1]++
		}
		for i := range x.Cols {
			c.offsets[i+1] += c.offsets[i]
		}
	} else {
		for i, e := range c.entries {
			if i == 0 || e.feature != c.entries[i-1].feature {
				c.nonempty = append(c.nonempty, int(e.feature))
			}
		}
	}
	return c
}

func (c *forestColumns) column(f int) []cartEntry {
	if c.offsets != nil {
		return c.entries[c.offsets[f]:c.offsets[f+1]]
	}
	lo := sort.Search(len(c.entries), func(i int) bool { return int(c.entries[i].feature) >= f })
	end := lo
	for end < len(c.entries) && int(c.entries[end].feature) == f {
		end++
	}
	return c.entries[lo:end]
}

type sparseForestBuilder struct {
	cartBuilder
	columns     *forestColumns
	counts      []int
	entries     []cartEntry
	nodes       forestTree
	permutation map[int]int
}

func (c *forestColumns) builder(cfg cartConfig, yi []int, classes int) *sparseForestBuilder {
	n := len(yi)
	sc, _ := cartScratchPool.Get().(*cartScratch)
	if sc == nil {
		sc = &cartScratch{}
	}
	sc.totCnt = grownTo(sc.totCnt, classes)
	sc.leftCnt = grownTo(sc.leftCnt, classes)
	sc.sortBuf = grownTo(sc.sortBuf, n)
	clear(sc.sortBuf)
	sc.sparseEntries = grownTo(sc.sparseEntries, n)
	b := &sparseForestBuilder{
		cartBuilder: cartBuilder{cfg: cfg, yi: yi, nClasses: classes, rng: &lcg{}, totCnt: sc.totCnt, leftCnt: sc.leftCnt, scratch: sc},
		columns:     c, counts: sc.sortBuf, entries: sc.sparseEntries, nodes: sc.nodes,
	}
	if cfg.maxFeatures < c.d {
		sc.featSub = grownTo(sc.featSub, cfg.maxFeatures)
		b.featSub = sc.featSub
		if c.offsets == nil {
			b.permutation = make(map[int]int, cfg.maxFeatures)
		} else {
			sc.featPool = grownTo(sc.featPool, c.d)
			b.featPool = sc.featPool
			for i := range b.featPool {
				b.featPool[i] = i
			}
		}
	}
	b.buildCLogC(n)
	return b
}

func (b *sparseForestBuilder) release() {
	b.scratch.nodes = b.nodes
	if cap(b.entries) > 1<<16 {
		b.scratch.sparseEntries = nil
	}
	b.cartBuilder.release()
}

func (b *sparseForestBuilder) build(idx []int, seed uint64) forestTree {
	b.rng.state = nonzero(seed)
	b.nodes = append(b.nodes[:0], forestNode{})
	root := b.grow(idx, 0)
	b.nodes[0] = root
	return slices.Clone(b.nodes)
}

// For huge feature spaces, represent only displaced positions in
// the partial Fisher-Yates shuffle. Positions below i are never read again.
func (b *sparseForestBuilder) features() []int {
	d := b.columns.d
	if b.cfg.maxFeatures >= d {
		if b.columns.offsets == nil {
			return b.columns.nonempty
		}
		return b.candidateFeatures(d)
	}
	if b.permutation == nil {
		// Only the selected positions and their original locations were
		// displaced. Restore the identity permutation in O(maxFeatures).
		for i := range b.featSub {
			j := i + b.rng.intn(d-i)
			b.featPool[i], b.featPool[j] = b.featPool[j], b.featPool[i]
			b.featSub[i] = b.featPool[i]
		}
		for i, v := range b.featSub {
			b.featPool[i] = i
			b.featPool[v] = v
		}
		slices.Sort(b.featSub)
		return b.featSub
	}
	clear(b.permutation)
	for i := range b.featSub {
		j := i + b.rng.intn(d-i)
		a, ok := b.permutation[i]
		if !ok {
			a = i
		}
		v, ok := b.permutation[j]
		if !ok {
			v = j
		}
		b.featSub[i] = v
		b.permutation[j] = a
	}
	slices.Sort(b.featSub)
	return b.featSub
}

func (b *sparseForestBuilder) grow(idx []int, depth int) forestNode {
	n := len(idx)
	pred, imp := b.classifyCounts(idx)
	leaf := forestNode{value: float64(pred)}
	if b.stop(n, depth, imp) {
		return leaf
	}
	for _, i := range idx {
		b.counts[i]++
	}
	lower, gainPerRow, totalSq := b.sparseBounds(n, imp)
	feat, thr, cost := -1, 0., math.Inf(1)
	for _, f := range b.features() {
		col := b.entries[:0]
		for _, e := range b.columns.column(f) {
			for range b.counts[e.row] {
				col = append(col, e)
			}
		}
		if len(col) < b.cfg.minSamplesLeaf || lower-float64(len(col))*gainPerRow > cost {
			continue
		}
		best := cartSparseSplit{cost: cost}
		b.sweepSparse(col, n, totalSq, &best)
		if best.col != nil {
			feat, thr, cost = f, best.threshold, best.cost
			if b.optimalGini(cost, n) {
				break
			}
		}
	}
	// Repurpose multiplicities as side flags for the chosen split.
	// Only mark rows on the opposite side from the implicit zeros.
	mid := 0
	if feat >= 0 {
		for _, e := range b.columns.column(feat) {
			if (e.value <= thr) != (thr >= 0) && b.counts[e.row] != 0 {
				b.counts[e.row] = -1
			}
		}
		for h, i := range idx {
			if (b.counts[i] < 0) != (thr >= 0) {
				idx[mid], idx[h] = i, idx[mid]
				mid++
			}
		}
	}
	for _, i := range idx {
		b.counts[i] = 0
	}
	if feat < 0 {
		return leaf
	}
	slot := len(b.nodes)
	b.nodes = append(b.nodes, forestNode{}, forestNode{})
	left := b.grow(idx[:mid], depth+1)
	right := b.grow(idx[mid:], depth+1)
	b.nodes[slot], b.nodes[slot+1] = left.at(slot), right.at(slot+1)
	return forestNode{left: uint32(slot), feature: uint32(feat), value: thr}
}
