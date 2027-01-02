package classic

import (
	"fmt"
	"math"
	"slices"
)

// LeaveOneOut predicts every row using the other rows as training data.
// It builds at most one search index and does not change m. Features must be
// finite and k must be smaller than the number of rows. Duplicate rows
// remain eligible, with ties resolved by original training index.
func (m *KNNClassifier) LeaveOneOut(x [][]float64, y []int) ([]int, error) {
	csr, err := m.cfg.prepareLOO(x, len(y))
	if err != nil {
		return nil, err
	}
	if csr != nil {
		defer releaseCompressedRows(csr)
	}
	return m.folds(x, csr, y), nil
}

// LeaveOneOutCSR predicts each compressed row from all other rows.
// Equal distances use the original row order. The input is borrowed
// only for the call and the fitted model is unchanged.
func (m *KNNClassifier) LeaveOneOutCSR(x CSR, y []int) ([]int, error) {
	if err := m.cfg.validateLOOCSR(x, len(y)); err != nil {
		return nil, err
	}
	return m.folds(nil, &x, y), nil
}

func (m *KNNClassifier) folds(x [][]float64, csr *CSR, y []int) []int {
	classes, yi := encodeLabels(y)
	counts := make([]int, len(classes))
	for _, c := range yi {
		counts[c]++
	}
	if m.cfg.weights == KNNUniform && m.cfg.k == len(y)-1 {
		return allOtherVotes(classes, yi, counts)
	}
	model := KNNClassifier{cfg: m.cfg, classes: classes, yi: yi}
	out := make([]int, len(y))
	m.cfg.otherRows(x, csr, func(i int, nb []neighbour, s *knnScratch) {
		// Overflow can make every inverse distance zero. The first
		// surviving class then wins, even if it has no neighbor.
		if m.cfg.weights != KNNUniform && math.IsInf(nb[0].dist, 1) && yi[i] == 0 && counts[0] == 1 {
			out[i] = classes[1]
			return
		}
		out[i] = model.vote(nb, s)
	})
	return out
}

// With all other rows voting, only removal from the leading class
// can change the winner. Compare the first two counts in label order.
func allOtherVotes(classes, yi, counts []int) []int {
	first, second := 0, -1
	for j := 1; j < len(counts); j++ {
		if counts[j] > counts[first] {
			first, second = j, first
		} else if second < 0 || counts[j] > counts[second] {
			second = j
		}
	}
	alternate := first
	if second >= 0 && (counts[first] == counts[second] || counts[first]-1 == counts[second] && second < first) {
		alternate = second
	}
	out := make([]int, len(yi))
	for i, c := range yi {
		winner := first
		if c == first {
			winner = alternate
		}
		out[i] = classes[winner]
	}
	return out
}

// LeaveOneOut predicts every row using the other rows as training data.
// It builds at most one search index and does not change m. Features must be
// finite and k must be smaller than the number of rows. Inverse-distance
// weights are computed after the held-out observation is removed.
// With uniform weights and k = n-1, a compensated sum replaces distance
// sorting. Results can differ from individual fits by rounding.
func (m *KNNRegressor) LeaveOneOut(x [][]float64, y []float64) ([]float64, error) {
	csr, err := m.cfg.prepareLOO(x, len(y))
	if err != nil {
		return nil, err
	}
	if csr != nil {
		defer releaseCompressedRows(csr)
	}
	return m.folds(x, csr, y), nil
}

// LeaveOneOutCSR predicts each compressed row from all other rows.
// The input is borrowed only for the call and the fitted model is
// unchanged. The all-neighbor rounding rule of [KNNRegressor.LeaveOneOut]
// also applies here.
func (m *KNNRegressor) LeaveOneOutCSR(x CSR, y []float64) ([]float64, error) {
	if err := m.cfg.validateLOOCSR(x, len(y)); err != nil {
		return nil, err
	}
	return m.folds(nil, &x, y), nil
}

func (c knnConfig) validateLOOCSR(x CSR, n int) error {
	if x.Cols < 1 || len(x.RowPtr)-1 != n || c.k < 1 || c.k >= n {
		return fmt.Errorf("classic: invalid CSR nearest-neighbor leave-one-out dimensions or k")
	}
	_, err := x.validate()
	return err
}

func (m *KNNRegressor) folds(x [][]float64, csr *CSR, y []float64) []float64 {
	if m.cfg.weights == KNNUniform && m.cfg.k == len(y)-1 {
		if out := allOtherMeans(y); out != nil {
			return out
		}
	}
	model := KNNRegressor{cfg: m.cfg, y: y}
	out := make([]float64, len(y))
	m.cfg.otherRows(x, csr, func(i int, nb []neighbour, s *knnScratch) {
		out[i] = model.average(nb, s)
	})
	return out
}

func (c knnConfig) prepareLOO(x [][]float64, n int) (*CSR, error) {
	if _, err := validateXY(x, len(x), n); err != nil {
		return nil, err
	}
	if c.k < 1 || c.k >= n {
		return nil, fmt.Errorf("classic: knn leave-one-out needs 1 <= k < %d, got %d", n, c.k)
	}
	// Compression checks every entry for finiteness. Reuse those
	// validated rows as queries and avoid another full feature scan.
	// The compressor stores feature indices in uint16.
	if n >= 256 && c.k <= 64 && len(x[0]) >= 256 && len(x[0]) <= 1<<16 {
		if a := compressSparseRows(x); a != nil {
			if unitEntries(a.Values) || !repeatedQueries(x) {
				return a, nil
			}
			// Keep the duplicate grouping shortcut on real-valued rows.
			releaseCompressedRows(a)
			return nil, nil
		}
	}
	for i, row := range x {
		for _, v := range row {
			if !(math.Abs(v) <= math.MaxFloat64) {
				return nil, fmt.Errorf("classic: knn leave-one-out row %d has nonfinite features", i)
			}
		}
	}
	return nil, nil
}

// Deleting a training row keeps the relative order of every other
// index. The first k+1 neighbors therefore contain the k for this
// fold, even when duplicate observations push self out of the list.
func (c knnConfig) otherRows(x [][]float64, csr *CSR, body func(int, []neighbour, *knnScratch)) {
	k := c.k
	c.k++
	if csr != nil {
		newCSRNeighbors(*csr, c).csrRows(*csr, func(i int, nb []neighbour, s *knnScratch) { excludeNeighbor(i, nb, k, s, body) })
		return
	}
	if len(x) >= 256 && k <= 64 && repeatedQueries(x) {
		queries, heads, next, unique := groupQueries(x)
		if unique && completeGroups(queries, heads, next, k, c.metric) {
			s := new(knnScratch)
			nb := make([]neighbour, k+1)
			for _, head := range heads {
				i := head
				for j := range nb {
					nb[j].idx = i
					i = next[i]
				}
				for i = head; i >= 0; i = next[i] {
					excludeNeighbor(i, nb, k, s, body)
				}
			}
			return
		}
		newKNNSearch(x, c).predictRows(queries, func(group int, nb []neighbour, s *knnScratch) {
			for i := heads[group]; i >= 0; i = next[i] {
				excludeNeighbor(i, nb, k, s, body)
			}
		})
		return
	}
	newKNNSearch(x, c).predictRows(x, func(i int, nb []neighbour, s *knnScratch) { excludeNeighbor(i, nb, k, s, body) })
}

func excludeNeighbor(i int, nb []neighbour, k int, s *knnScratch, body func(int, []neighbour, *knnScratch)) {
	if nb[0].idx == i {
		body(i, nb[1:], s)
		return
	}
	for j := 1; j < k; j++ {
		if nb[j].idx == i {
			// Restore the ranking for any other rows sharing this query.
			self := nb[j]
			copy(nb[j:], nb[j+1:])
			body(i, nb[:k], s)
			copy(nb[j+1:], nb[j:k])
			nb[j] = self
			return
		}
	}
	body(i, nb[:k], s)
}

// A small sample gates grouping. The key is only a filter. Always
// compare all coordinates before sharing a neighbor list.
func queryKey(row []float64) [3]float64 { return [3]float64{row[0], row[len(row)/2], row[len(row)-1]} }

func groupQueries(x [][]float64) ([][]float64, []int, []int, bool) {
	unique := true
	byKey := make(map[[3]float64]int)
	var queries [][]float64
	var heads []int
	next := make([]int, len(x))
	// Prepend in reverse so each group visits training indices in order.
	for i := len(x) - 1; i >= 0; i-- {
		r := x[i]
		key := queryKey(r)
		g, ok := byKey[key]
		if !ok || !slices.Equal(queries[g], r) {
			// A collision may split identical observations across groups.
			// Shared queries remain safe, but require a real search.
			if ok {
				unique = false
			}
			g = len(queries)
			byKey[key] = g
			queries = append(queries, r)
			heads = append(heads, -1)
		}
		next[i] = heads[g]
		heads[g] = i
	}
	return queries, heads, next, unique
}

// If every group has at least k+1 rows, the first k+1 copies
// suffice. Keep the search when two distinct values might have a
// squared difference that underflows to zero. At magnitude 2^-450
// the gap to the adjacent float is at least 2^-503.
func completeGroups(queries [][]float64, heads, next []int, k int, metric KNNMetric) bool {
	for g, head := range heads {
		i := head
		for range k {
			i = next[i]
			if i < 0 {
				return false
			}
		}
		if metric != KNNManhattan {
			for _, v := range queries[g] {
				if v != 0 && math.Abs(v) < 0x1p-450 {
					return false
				}
			}
		}
	}
	return true
}

// Recover the rounding error of each addition, including the final
// subtraction. Fall back to the ranked path on nonfinite inputs or
// intermediate overflow.
func allOtherMeans(y []float64) []float64 {
	var total, correction float64
	for _, v := range y {
		sum := total + v
		if math.Abs(total) >= math.Abs(v) {
			correction += (total - sum) + v
		} else {
			correction += (v - sum) + total
		}
		total = sum
	}
	if !(math.Abs(total) <= math.MaxFloat64 && math.Abs(correction) <= math.MaxFloat64) {
		return nil
	}
	out := make([]float64, len(y))
	for i, v := range y {
		diff := total - v
		var err float64
		if math.Abs(total) >= math.Abs(v) {
			err = (total - diff) - v
		} else {
			err = (-v - diff) + total
		}
		out[i] = (diff + (correction + err)) / float64(len(y)-1)
		if !(math.Abs(out[i]) <= math.MaxFloat64) {
			return nil
		}
	}
	return out
}
