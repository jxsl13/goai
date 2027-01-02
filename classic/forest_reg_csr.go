package classic

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR trains a regression forest on compressed sparse rows and finite
// targets. Missing entries are positive zero. Store negative zeros
// explicitly to preserve the feature ordering used by Fit.
func (m *RandomForestRegressor) FitCSR(x CSR, y []float64) error {
	n := len(y)
	if n == 0 || len(x.RowPtr)-1 != n || x.Cols < 1 || uint64(x.Cols) > math.MaxUint32 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("classic: invalid CSR regression forest dimensions")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	for _, v := range y {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("classic: nonfinite regression target")
		}
	}
	if len(x.Values)/n == x.Cols {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.Fit(rows, y)
	}
	m.trees = m.cfg.fitTrees(nil, &x, nil, y, 0, x.Cols)
	m.nFeature = x.Cols
	return nil
}

// PredictCSR averages the trees' predictions for compressed sparse rows.
func (m *RandomForestRegressor) PredictCSR(x CSR) ([]float64, error) {
	if m.trees == nil || m.nFeature != x.Cols {
		return nil, fmt.Errorf("classic: regression forest needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	out := make([]float64, len(x.RowPtr)-1)
	if len(out) == 0 || m.trees.predictCSRBlocks(x, nil, nil, out) {
		return out, nil
	}
	work := func(lo, hi int) {
		if x.Cols <= 2048 {
			forestSparseTiles(x, out, lo, hi, m.trees.average)
			return
		}
		for i := lo; i < hi; i++ {
			q := x.row(i)
			var sum float64
			for _, root := range m.trees.roots {
				sum += m.trees.nodes[root:].predictSparse(q)
			}
			out[i] = sum / float64(len(m.trees.roots))
		}
	}
	if serialForest(len(out), len(m.trees.roots)) {
		work(0, len(out))
	} else {
		parallel.Rows(len(out), work)
	}
	return out, nil
}

// Unlike the classification builder, the regressor must keep every
// bootstrap draw in order. Even equal-valued rows can change the
// rounding of a target sum when a split is replayed.
type sparseRegForest struct {
	*sparseForestBuilder
	replay sparseRegressionTree
	source CSR
	active []int
	single []cartEntry
	epoch  int
}

func (c *forestColumns) regBuilder(cfg cartConfig, x [][]float64, y []float64, source CSR) *sparseRegForest {
	b := c.worker(cfg, len(y), 0)
	clear(b.counts)
	b.x, b.yf, b.regression = x, y, true
	n := len(y)
	sc := b.scratch
	sc.keyByID = grownTo(sc.keyByID, n)
	clear(sc.keyByID)
	b.keyByID = sc.keyByID
	// The classifier's pooled entry buffer holds the nonzero
	// bootstrap draws during regression replay.
	r := &sparseRegForest{
		sparseForestBuilder: b, source: source,
		replay: sparseRegressionTree{cartBuilder: &b.cartBuilder, order: make([]cartEntry, n), tmp: b.entries},
	}
	if source.Cols <= 1<<16 && cfg.maxFeatures >= 8 {
		r.active = make([]int, source.Cols)
		if source.Cols <= 4096 {
			sc.regSingle = grownTo(sc.regSingle, source.Cols)
			r.single = sc.regSingle
		}
	}
	return r
}

func (r *sparseRegForest) build(idx []int, seed uint64) forestTree {
	r.rng.state = nonzero(seed)
	r.nodes = append(r.nodes[:0], forestNode{})
	root := r.grow(idx, 0)
	r.nodes[0] = root
	return slices.Clone(r.nodes)
}

func (r *sparseRegForest) grow(idx []int, depth int) forestNode {
	n := len(idx)
	var sum, sq, peak float64
	for _, i := range idx {
		v := r.yf[i]
		sum += v
		sq += v * v
		peak = max(peak, math.Abs(v))
	}
	mean := sum / float64(n)
	variance := r.variance(idx, mean)
	leaf := forestNode{value: mean}
	if r.stop(n, depth, variance) {
		return leaf
	}
	margin := regressionMargin(n, peak)
	best := cartSparseSplit{cost: math.Inf(1)}
	limit := math.Inf(1)
	candidates := r.replay.candidates[:0]
	// Small descendants often touch a handful of columns. Mark those
	// from their rows before probing the shared feature lists.
	filter := len(r.active) > 0 && n <= len(r.yf)/32
	if filter {
		r.epoch++
		for _, i := range idx {
			r.counts[i]++
			if r.counts[i] != 1 {
				continue
			}
			q := r.source.row(i)
			for h, j := range q.cols {
				if q.vals[h] == 0 {
					continue
				}
				if r.single != nil {
					// Repeated bootstrap draws count as one source row.
					// A second source row invalidates the singleton shortcut.
					if r.active[j] != r.epoch {
						r.single[j] = cartEntry{row: uint32(i), value: q.vals[h]}
					} else {
						r.single[j].value = 0
					}
				}
				r.active[j] = r.epoch
			}
		}
	} else {
		for _, i := range idx {
			r.counts[i]++
		}
	}
	for _, f := range r.features() {
		if filter && r.active[f] != r.epoch {
			continue
		}
		col := r.columns.column(f)
		if len(col) == 0 {
			continue
		}
		if !(margin < variance*float64(n)) {
			r.exact(idx, col, &best)
			continue
		}
		entries := col
		if filter && r.single != nil && r.single[f].value != 0 {
			entries = r.single[f : f+1]
		}
		estimate := r.estimate(entries, n, sum, sq)
		if estimate > limit || math.IsInf(estimate, 1) {
			continue
		}
		limit = min(limit, estimate+2*margin)
		candidates = append(candidates, regressionCandidate{col, estimate})
	}
	r.replay.candidates = candidates
	for _, c := range candidates {
		if c.estimate <= limit {
			r.exact(idx, c.col, &best)
		}
	}
	for _, i := range idx {
		r.counts[i] = 0
	}
	if best.col == nil {
		return leaf
	}
	for _, e := range best.col {
		r.keyByID[e.row] = e.value
	}
	mid, right := 0, 0
	for _, i := range idx {
		if r.keyByID[i] <= best.threshold {
			idx[mid] = i
			mid++
		} else {
			r.position[right] = i
			right++
		}
	}
	copy(idx[mid:], r.position[:right])
	for _, e := range best.col {
		r.keyByID[e.row] = 0
	}
	slot := len(r.nodes)
	r.nodes = append(r.nodes, forestNode{}, forestNode{})
	a := r.grow(idx[:mid], depth+1)
	b := r.grow(idx[mid:], depth+1)
	r.nodes[slot], r.nodes[slot+1] = a.at(slot), b.at(slot+1)
	return forestNode{left: uint32(slot), feature: best.col[0].feature, value: best.threshold}
}

// Estimate split costs directly on the shared list. Omitted rows
// have zero weight and cannot define a gap. All bootstrap copies of
// an active row move together. The margin covers only screening, so
// the winner is always replayed with individual draws.
func (r *sparseRegForest) estimate(col []cartEntry, n int, sum, sq float64) float64 {
	minLeaf := max(1, r.cfg.minSamplesLeaf)
	best := math.Inf(1)
	score := func(p int, s float64) {
		if p >= minLeaf && n-p >= minLeaf {
			other := sum - s
			best = min(best, sq-s*s/float64(p)-other*other/float64(n-p))
		}
	}
	// Starting at both extremes lets us skip the entire zero run
	// without subtracting two rounded sums to reach the next value.
	var left, right int
	var ls, rs, prev, next float64
	i := 0
	for ; i < len(col) && col[i].value < 0; i++ {
		e := col[i]
		w := r.counts[e.row]
		if w == 0 {
			continue
		}
		if e.value-prev > featureThreshold {
			score(left, ls)
		}
		ls += float64(w) * r.yf[e.row]
		left += w
		prev = e.value
	}
	for j := len(col) - 1; j >= i; j-- {
		e := col[j]
		w := r.counts[e.row]
		if w == 0 {
			continue
		}
		if next-e.value > featureThreshold {
			score(right, rs)
		}
		rs += float64(w) * r.yf[e.row]
		right += w
		next = e.value
	}
	if left+right == n {
		// No zeros in this node. Only the gap across signs remains.
		if next-prev > featureThreshold {
			score(left, ls)
		}
	} else {
		if -prev > featureThreshold {
			score(left, ls)
		}
		if next > featureThreshold {
			score(right, rs)
		}
	}
	return best
}

func (r *sparseRegForest) exact(idx []int, col []cartEntry, best *cartSparseSplit) {
	f := col[0].feature
	if len(idx) >= treeRadixCutoff && len(r.columns.negative[f]) == 0 && r.replayColumn(idx, col, best) {
		return
	}
	for _, e := range col {
		r.keyByID[e.row] = e.value
	}
	for _, i := range r.columns.negative[f] {
		r.keyByID[i] = math.Copysign(0, -1)
	}
	order := r.replay.order[:len(idx)]
	if len(idx) < treeRadixCutoff {
		// The tiny-node comparison sort can permute ties. Use the same
		// comparator and original draw sequence as radixByFeature.
		for h, i := range idx {
			order[h] = cartEntry{row: uint32(i), value: r.keyByID[i]}
		}
		slices.SortFunc(order, func(a, b cartEntry) int { return cmp.Compare(a.value, b.value) })
	} else {
		// Reserve a contiguous run for each active nonzero value.
		// position maps source rows to their run's cursor. A second
		// pass in draw order then reproduces stable radix ties.
		runs := r.replay.tmp[:0]
		size, neg := 0, 0
		for _, e := range col {
			w := r.counts[e.row]
			if w == 0 {
				continue
			}
			if len(runs) == 0 || runs[len(runs)-1].value != e.value {
				runs = append(runs, cartEntry{value: e.value, feature: uint32(size)})
			}
			r.position[e.row] = len(runs) - 1
			size += w
			if e.value < 0 {
				neg = size
			}
		}
		zeros := len(idx) - size
		// Negative zeros precede positive zeros, but each sign must
		// retain its own draw order. Buffer positive zeros separately.
		positive := r.replay.tmp[len(runs):][:0]
		for _, i := range idx {
			v := r.keyByID[i]
			if v != 0 {
				run := &runs[r.position[i]]
				dst := int(run.feature)
				run.feature++
				if v > 0 {
					dst += zeros
				}
				order[dst] = cartEntry{value: v, row: uint32(i)}
			} else if math.Signbit(v) || r.x != nil && math.Signbit(r.x[i][f]) {
				order[neg] = cartEntry{row: uint32(i), value: math.Copysign(0, -1)}
				neg++
			} else {
				positive = append(positive, cartEntry{row: uint32(i)})
			}
		}
		copy(order[neg:], positive)
	}
	for _, e := range col {
		r.keyByID[e.row] = 0
	}
	for _, i := range r.columns.negative[f] {
		r.keyByID[i] = 0
	}
	r.replay.exactSplit(order, col, best)
}

// All-feature trees use first-column order for leaf statistics and
// one root sort for all descendants, just like standalone CART.
func bootstrapRegTree(x CSR, dense [][]float64, y []float64, idx []int, cfg cartConfig) forestTree {
	train := CSR{Cols: x.Cols, RowPtr: make([]int, len(idx)+1)}
	b := cartBuilder{cfg: cfg, regression: true, yf: make([]float64, len(idx))}
	if dense != nil {
		b.x = make([][]float64, len(idx))
	}
	for h, i := range idx {
		b.yf[h] = y[i]
		if dense != nil {
			b.x[h] = dense[i]
		}
		train.RowPtr[h+1] = train.RowPtr[h] + x.RowPtr[i+1] - x.RowPtr[i]
	}
	train.ColInd = make([]int, train.RowPtr[len(idx)])
	train.Values = make([]float64, len(train.ColInd))
	for h, i := range idx {
		q := x.row(i)
		copy(train.ColInd[train.RowPtr[h]:], q.cols)
		copy(train.Values[train.RowPtr[h]:], q.vals)
	}
	return compactTree(b.buildSparseRegression(train), false)
}
