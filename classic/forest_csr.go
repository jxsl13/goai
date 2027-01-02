package classic

import (
	"fmt"
	"math"
	"math/bits"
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

// PredictCSR uses the fitted voting rule on compressed sparse rows.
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
	if m.trees.predictCSRBlocks(x, m.classes, out, nil) {
		return out, nil
	}
	if n >= 32 && x.Cols <= 2048 && len(m.trees.roots) >= 16 {
		blocks := (n + 31) / 32
		parallel.Rows(blocks, func(lo, hi int) { forestSparseTiles(x, out, lo*32, min(hi*32, n), m.vote) })
		return out, nil
	}
	work := func(lo, hi int) {
		if m.trees.soft != nil {
			votes := make([]float64, len(m.classes))
			for i := lo; i < hi; i++ {
				clear(votes)
				q := x.row(i)
				for t, root := range m.trees.roots {
					m.trees.soft[t].add(votes, int(m.trees.nodes[root:].predictSparse(q)))
				}
				out[i] = m.classes[mostVotes(votes)]
			}
			return
		}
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
					class = int(t.predictSparse(q))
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

func forestSparseTiles[T int | float64](x CSR, out []T, lo, hi int, vote func([][]float64, []T)) {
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
		vote(tile, out[start:start+len(tile)])
		for i, row := range tile {
			for _, j := range x.row(start + i).cols {
				row[j] = 0
			}
		}
	}
}

// All bootstrap samples share one immutable feature order.
type forestColumns struct {
	source   CSR
	d        int
	offsets  []int
	entries  []cartEntry
	nonempty []int
	negative map[uint32][]int
}

func newForestColumns(x CSR) *forestColumns {
	c := &forestColumns{source: x, d: x.Cols, entries: cartEntries(x)}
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
	columns          *forestColumns
	counts, position []int
	entries          []cartEntry
	nodes            forestTree
	permutation      map[int]int
	maxWeight        int
	active           [16]uint64 // used only until the current split is chosen
}

func (c *forestColumns) builder(cfg cartConfig, yi []int, classes int) *sparseForestBuilder {
	b := c.worker(cfg, len(yi), classes)
	b.yi = yi
	return b
}

func (c *forestColumns) worker(cfg cartConfig, n, classes int) *sparseForestBuilder {
	sc, _ := cartScratchPool.Get().(*cartScratch)
	if sc == nil {
		sc = &cartScratch{}
	}
	sc.totCnt = grownTo(sc.totCnt, classes)
	sc.leftCnt = grownTo(sc.leftCnt, classes)
	sc.sortBuf = grownTo(sc.sortBuf, n)
	sc.idxBuf = grownTo(sc.idxBuf, n)
	sc.sparseEntries = grownTo(sc.sparseEntries, n)
	b := &sparseForestBuilder{
		cartBuilder: cartBuilder{cfg: cfg, nClasses: classes, rng: &lcg{}, totCnt: sc.totCnt, leftCnt: sc.leftCnt, scratch: sc},
		columns:     c, counts: sc.sortBuf, position: sc.idxBuf, entries: sc.sparseEntries, nodes: sc.nodes,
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
	// Compact bootstrap draws in place. Positions are one-based so
	// zero can denote samples absent from this tree.
	clear(b.position)
	b.maxWeight = 1
	unique := idx[:0]
	for _, i := range idx {
		if b.position[i] == 0 {
			unique = append(unique, i)
			b.position[i] = len(unique)
			b.counts[i] = 1
		} else {
			b.counts[i]++
			b.maxWeight = max(b.maxWeight, b.counts[i])
		}
	}
	root := b.grow(unique, 1, len(idx), 0)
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
		// The draw has no duplicates. Enumerate set bits in ascending
		// feature order to preserve split tie breaks without sorting.
		if d <= 4096 && len(b.featSub) >= 12 && d <= 128*len(b.featSub) {
			var selected [64]uint64
			for _, f := range b.featSub {
				selected[f/64] |= 1 << uint(f%64)
			}
			h := 0
			for j, word := range selected[:(d+63)/64] {
				for ; word != 0; word &= word - 1 {
					b.featSub[h] = 64*j + bits.TrailingZeros64(word)
					h++
				}
			}
		} else {
			slices.Sort(b.featSub)
		}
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

func (b *sparseForestBuilder) grow(idx []int, base, n, depth int) forestNode {
	clear(b.totCnt)
	for _, i := range idx {
		b.totCnt[b.yi[i]] += b.counts[i]
	}
	pred := mostVotes(b.totCnt)
	imp := b.impurityCounts(b.totCnt, n)
	if b.stop(n, depth, imp) {
		return forestNode{value: float64(b.leafClass(pred, n))}
	}
	lower, gainPerRow, totalSq := b.sparseBounds(n, imp)
	feat, thr, cost := -1, 0., math.Inf(1)
	// Sparse nodes can exclude empty columns from the candidate
	// list without visiting every training row that has that feature.
	active := &b.active
	features := b.features()
	filter := b.columns.d <= 1024 && len(idx) <= len(features)*2
	if filter {
		clear(active[:(b.columns.d+63)/64])
		for _, i := range idx {
			for _, f := range b.columns.source.row(i).cols {
				active[f/64] |= 1 << uint(f%64)
			}
		}
	}
	large := len(idx)*8 >= len(b.position)
	minRows := 0
	var winner []cartEntry
	for _, f := range features {
		if filter && active[f/64]&(1<<uint(f%64)) == 0 {
			continue
		}

		// A node owns a contiguous range in the unique-row permutation.
		// Filter the sorted posting once, leaving multiplicity in counts.
		source := b.columns.column(f)
		if len(source) < minRows {
			continue
		}
		col := b.entries[:len(source)]
		stored, used := 0, 0
		if large {
			// Both differences are nonnegative exactly inside the
			// node range. The row limit keeps both in signed range.
			// The next entry overwrites a rejected row.
			end := base + len(idx) - 1
			for _, e := range source {
				pos := b.position[e.row]
				mask := ^(((pos - base) | (end - pos)) >> (bits.UintSize - 1))
				col[used] = e
				used -= mask
				stored += b.counts[e.row] & mask
			}
		} else {
			for _, e := range source {
				if uint(b.position[e.row]-base) < uint(len(idx)) {
					col[used] = e
					used++
					stored += b.counts[e.row]
				}
			}
		}
		col = col[:used]
		if used == 0 || stored < b.cfg.minSamplesLeaf || lower-float64(stored)*gainPerRow > cost {
			continue
		}
		best := cartSparseSplit{cost: cost}
		b.sweepSparse(col, n, totalSq, &best, b.counts, stored)
		if best.col != nil {
			feat, thr, cost = f, best.threshold, best.cost
			// Each posting can contribute at most maxWeight draws.
			// Round down to keep borderline features for the exact sweep.
			if lower > cost {
				minRows = int((lower - cost) / (gainPerRow * float64(b.maxWeight)))
			}
			if !large {
				// The live prefix is at most len(idx), so the unused tail
				// can preserve the winner until partitioning.
				winner = b.entries[len(b.entries)-len(col):]
				copy(winner, col)
			}
			if b.optimalGini(cost, n) {
				break
			}
		}
	}
	if feat < 0 {
		return forestNode{value: float64(b.leafClass(pred, n))}
	}
	// Move only the stored rows on the side opposite the implicit
	// zeros. Update both positions after each swap so other feature
	// lists need no partitioning, even when bootstrap rows repeat.
	mid, leftN := 0, 0
	if thr >= 0 {
		mid, leftN = len(idx), n
	}
	if large {
		winner = b.columns.column(feat)
	}
	for _, e := range winner {
		pos := b.position[e.row] - base
		if uint(pos) >= uint(len(idx)) || (e.value <= thr) == (thr >= 0) {
			continue
		}
		dst := mid
		if thr >= 0 {
			mid--
			dst = mid
			leftN -= b.counts[e.row]
		} else {
			mid++
			leftN += b.counts[e.row]
		}
		idx[dst], idx[pos] = idx[pos], idx[dst]
		b.position[idx[dst]] = base + dst
		b.position[idx[pos]] = base + pos
	}
	slot := len(b.nodes)
	b.nodes = append(b.nodes, forestNode{}, forestNode{})
	left := b.grow(idx[:mid], base, leftN, depth+1)
	right := b.grow(idx[mid:], base+mid, n-leftN, depth+1)
	b.nodes[slot], b.nodes[slot+1] = left.at(slot), right.at(slot+1)
	return forestNode{left: uint32(slot), feature: uint32(feat), value: thr}
}

func (t forestTree) predictSparse(q csrRow) float64 {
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
	return t[p].value
}
