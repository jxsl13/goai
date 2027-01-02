package classic

import (
	"fmt"
	"math"
	"slices"
)

type csrKNN struct {
	x   CSR
	cfg knnConfig
	csrPostings
	norms           []neighbour
	longest         int
	direct          bool
	binary          bool
	rowNorm, posted []float64
	lastFirst       int
	minFirst        float64
}

func (s *knnScratch) release() {
	if cap(s.h.items) <= 4096 && cap(s.w) <= 4096 && cap(s.scores) <= 4096 && cap(s.packedScores) <= 65536 && cap(s.marks) <= 65536 && cap(s.histogram) <= 65536 && cap(s.query.cols) <= 4096 {
		knnScratchPool.Put(s)
	}
}

func newCSRNeighbors(x CSR, cfg knnConfig) knnIndex {
	p := &csrKNN{x: x, cfg: cfg, csrPostings: indexCSR(x), norms: make([]neighbour, len(x.RowPtr)-1)}
	l1 := cfg.metric == KNNManhattan
	p.minFirst = math.Inf(1)
	for i := range p.norms {
		row := x.row(i)
		p.longest = max(p.longest, len(row.cols))
		if l1 {
			if len(row.cols) == 0 {
				p.minFirst = 0
			} else {
				p.lastFirst = max(p.lastFirst, row.cols[0])
				p.minFirst = min(p.minFirst, math.Abs(row.vals[0]))
			}
		}
		p.norms[i] = neighbour{csrDistance(row, csrRow{}, cfg.metric == KNNManhattan, math.Inf(1)), i}
	}
	// A sorted array is also a min-heap for ordinary real queries.
	// For binary queries it gives the exact order of disjoint rows.
	if p.longest <= 1<<29 && unitEntries(x.Values) {
		p.binary = true
		slices.SortFunc(p.norms, compareNeighbors)
		return knnIndex{sparse: p, search: p.dense}
	}
	if p.useBounds() {
		p.indexBounds()
	}
	// Heapify in linear time. A lower bound at any node covers its
	// entire subtree when we later examine disjoint rows.
	for i := len(p.norms)/2 - 1; i >= 0; i-- {
		v := p.norms[i]
		j := i
		for child := 2*j + 1; child < len(p.norms); child = 2*j + 1 {
			if child+1 < len(p.norms) && p.norms[child+1].dist < p.norms[child].dist {
				child++
			}
			if v.dist <= p.norms[child].dist {
				break
			}
			p.norms[j] = p.norms[child]
			j = child
		}
		p.norms[j] = v
	}
	return knnIndex{sparse: p, search: p.dense}
}

func (p *csrKNN) dense(row []float64, s *knnScratch) []neighbour {
	q := &s.query
	q.cols, q.vals = q.cols[:0], q.vals[:0]
	if len(row) >= 96 && len(row) <= binaryMaxFeatures {
		var scan olsRow
		scan.scan(row, 0)
		if scan.count >= 0 {
			for _, col := range scan.cols[:scan.count] {
				q.cols = append(q.cols, int(col))
				q.vals = append(q.vals, row[col])
			}
			return p.nearest(*q, s)
		}
	}
	for j, v := range row {
		if v != 0 {
			if !(math.Abs(v) < math.Inf(1)) {
				return nil
			}
			q.cols = append(q.cols, j)
			q.vals = append(q.vals, v)
		}
	}
	return p.nearest(*q, s)
}

func (p *csrKNN) nearest(q csrRow, s *knnScratch) []neighbour {
	n := len(p.norms)
	h := &s.h
	h.reset(p.cfg.k)
	l1 := p.cfg.metric == KNNManhattan
	if len(s.marks) < n {
		s.marks = make([]uint32, n)
	}
	s.generation++
	if s.generation == 0 {
		clear(s.marks)
		s.generation = 1
	}
	tag := s.generation
	if p.binary && len(q.cols) <= 1<<29 && unitEntries(q.vals) {
		return p.binaryNeighbors(q, s)
	}
	limit := math.Inf(1)
	visit := func(i int) {
		r := p.x.row(i)
		var cost float64
		if len(r.cols) > 0 && len(q.cols) > 0 && len(r.cols) <= 8 && len(q.cols) <= 8 && r.cols[0] == q.cols[0] {
			cost = knnShortCost(r, q, l1)
		} else {
			cost = csrDistance(r, q, l1, limit)
		}
		if cost > limit {
			return
		}
		if l1 {
			h.consider(neighbour{cost, i})
			if h.full() {
				limit = h.worst()
			}
		} else {
			h.considerSquared(cost, i)
			limit = h.squaredLimit
		}
	}
	// Prefer a large query coordinate with a short posting list. Every
	// unseen row pays at least the cost of omitting this coordinate.
	pivot := -1
	best := -1.
	for j, v := range q.vals {
		score := math.Abs(v) / float64(1+len(p.list(q.cols[j])))
		if score > best {
			best, pivot = score, j
		}
	}
	var norm float64
	filtered := false
	if p.posted != nil && len(q.cols) <= 32 && pivot >= 0 {
		norm, filtered = p.filterCandidates(q, s, pivot, l1, visit)
	}
	if !filtered {
		budget := n
		if pivot >= 0 {
			ids := p.list(q.cols[pivot])
			for _, i := range ids {
				if s.marks[i] != tag {
					s.marks[i] = tag
					visit(i)
				}
			}
			v := q.vals[pivot]
			cost := math.Abs(v)
			if !l1 {
				cost = v * v
			} else if pivot == 0 && (len(q.cols) == 1 || q.cols[1] > p.lastFirst) {
				// Every unvisited row omits the pivot, and its own
				// leading column precedes the rest of the query. The two
				// unmatched magnitudes lower-bound the ordered sum even
				// with intervening nonnegative terms. Empty rows set
				// minFirst to zero.
				cost += p.minFirst
			}
			if cost > limit {
				return h.ranked()
			}
			budget -= len(ids)
		}
		for j, col := range q.cols {
			if j != pivot {
				ids := p.list(col)
				budget -= len(ids)
				if budget < 0 {
					for i := range n {
						if s.marks[i] != tag {
							visit(i)
						}
					}
					return h.ranked()
				}
				for _, i := range ids {
					if s.marks[i] != tag {
						s.marks[i] = tag
						visit(i)
					}
				}
			}
			v := q.vals[j]
			if l1 {
				norm += math.Abs(v)
			} else {
				norm += v * v
			}
			if norm > limit {
				return h.ranked()
			}
		}
	} else if norm > limit {
		return h.ranked()
	}
	// Remaining rows are disjoint. Their costs are sums of the two norms
	// in a different order. Bound rounding for at most 65536 terms, then
	// verify surviving rows with the same ordered merge as overlapping rows.
	// A depth-first traversal needs at most one pending sibling
	// per bit of an int. Never prune on equality at the cutoff.
	var pending [64]int
	used := 1
	for used > 0 {
		used--
		pos := pending[used]
		r := p.norms[pos]
		if r.dist > limit || (p.longest+len(q.cols) <= 65536 && norm+r.dist > limit*(1+1e-10)+1e-280) {
			continue
		}
		if s.marks[r.idx] != tag {
			visit(r.idx)
		}
		if child := 2*pos + 1; child < n {
			if child+1 < n {
				pending[used] = child + 1
				used++
			}
			pending[used] = child
			used++
		}
	}
	return h.ranked()
}

func finiteQuery(row []float64) bool {
	for _, v := range row {
		if !(math.Abs(v) < math.Inf(1)) {
			return false
		}
	}
	return true
}

func (cfg knnConfig) fitCSR(x CSR, n int) (knnIndex, error) {
	if x.Cols < 1 || n < 1 || len(x.RowPtr)-1 != n || cfg.k < 1 || cfg.k > n {
		return knnIndex{}, fmt.Errorf("classic: invalid CSR nearest-neighbor dimensions or k")
	}
	if _, err := x.validate(); err != nil {
		return knnIndex{}, err
	}
	// A retained posting index must remain consistent with the training data.
	x.RowPtr = slices.Clone(x.RowPtr)
	x.ColInd = slices.Clone(x.ColInd)
	x.Values = slices.Clone(x.Values)
	index := newCSRNeighbors(x, cfg)
	index.sparse.direct = true
	return index, nil
}

// FitCSR fits a nearest-neighbor classifier on compressed sparse rows.
// The index owns a copy of the input. Queries may be dense or CSR
// and must have finite feature values.
func (m *KNNClassifier) FitCSR(x CSR, y []int) error {
	index, err := m.cfg.fitCSR(x, len(y))
	if err != nil {
		return err
	}
	m.classes, m.yi = encodeLabels(y)
	m.knnIndex, m.nFeat, m.fitted = index, x.Cols, true
	return nil
}

// FitCSR fits a nearest-neighbor regressor on compressed sparse rows.
// The index copies the features and targets. Dense and CSR queries
// must have finite feature values.
func (m *KNNRegressor) FitCSR(x CSR, y []float64) error {
	index, err := m.cfg.fitCSR(x, len(y))
	if err != nil {
		return err
	}
	m.y = slices.Clone(y)
	m.knnIndex, m.nFeat, m.fitted = index, x.Cols, true
	return nil
}

func (index knnIndex) checkCSR(x CSR, d int) error {
	if index.search == nil {
		return fmt.Errorf("classic: CSR prediction before Fit")
	}
	if x.Cols != d {
		return fmt.Errorf("classic: CSR width %d, want %d", x.Cols, d)
	}
	_, err := x.validate()
	return err
}

// Use one reusable dense row per worker for models fitted with an
// index that needs dense input. No query batch is materialized.
func (index knnIndex) csrRows(x CSR, body func(int, []neighbour, *knnScratch)) {
	index.csrSelected(x, nil, body)
}

func (index knnIndex) csrSelected(x CSR, ids []int, body func(int, []neighbour, *knnScratch)) {
	n := len(x.RowPtr) - 1
	if ids != nil {
		n = len(ids)
	}
	if n == 0 {
		return
	}
	knnParallelChunks(n, func(lo, hi int) {
		query := func(i int) csrRow {
			if ids != nil {
				i = ids[i]
			}
			return x.row(i)
		}
		s := knnScratchPool.Get().(*knnScratch)
		defer s.release()
		if index.sparse != nil {
			for i := lo; i < hi; i++ {
				body(i, index.sparse.nearest(query(i), s), s)
			}
			return
		}
		row := make([]float64, x.Cols)
		for i := lo; i < hi; i++ {
			q := query(i)
			for j, c := range q.cols {
				row[c] = q.vals[j]
			}
			body(i, index.search(row, s), s)
			for _, c := range q.cols {
				row[c] = 0
			}
		}
	})
}

// PredictCSR predicts a class label for each compressed sparse query.
// Ties and weighting follow [KNNClassifier.Predict].
func (m *KNNClassifier) PredictCSR(x CSR) ([]int, error) {
	if err := m.checkCSR(x, m.nFeat); err != nil {
		return nil, err
	}
	out := make([]int, len(x.RowPtr)-1)
	m.evaluateSparse(x, nil, out, false)
	return out, nil
}

// PredictProbaCSR returns vote shares in [KNNClassifier.Classes] order
// for each compressed sparse query.
func (m *KNNClassifier) PredictProbaCSR(x CSR) ([][]float64, error) {
	if err := m.checkCSR(x, m.nFeat); err != nil {
		return nil, err
	}
	out, data, err := knnProbabilityRows(len(x.RowPtr)-1, len(m.classes))
	if err != nil {
		return nil, err
	}
	m.evaluateSparse(x, data, nil, false)
	return out, nil
}

// PredictCSR predicts one target per compressed sparse query with
// the same weights and tie order as [KNNRegressor.Predict].
func (m *KNNRegressor) PredictCSR(x CSR) ([]float64, error) {
	if err := m.checkCSR(x, m.nFeat); err != nil {
		return nil, err
	}
	out := make([]float64, len(x.RowPtr)-1)
	var ids []int
	if b := compactKNNRows(x); b != nil {
		ids = b.ids
		defer expandPredictions(b, out)
	}
	m.csrSelected(x, ids, func(i int, nb []neighbour, s *knnScratch) { out[i] = m.average(nb, s) })
	return out, nil
}
