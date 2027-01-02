package classic

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR trains on compressed sparse rows and finite regression targets.
// Both exact and histogram boosting treat missing entries as positive
// zero. Store negative zeros explicitly to preserve signed-zero ordering.
// The row and column limits are 2^31-1 and 2^32-1 respectively.
func (m *GradientBoostingRegressor) FitCSR(x CSR, y []float64) error {
	if err := validateBoostCSR(x, len(y)); err != nil {
		return err
	}
	for _, v := range y {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("classic: nonfinite boosting target")
		}
	}
	return m.fitBoost(nil, &x, len(y), x.Cols, y)
}

// FitCSR trains a binary classifier on compressed sparse rows with
// labels 0 and 1. Both exact and histogram boosting treat missing
// entries as positive zero. Inputs are not retained. The row and column
// limits are 2^31-1 and 2^32-1 respectively.
func (m *GradientBoostingClassifier) FitCSR(x CSR, y []int) error {
	if err := validateBoostCSR(x, len(y)); err != nil {
		return err
	}
	return m.fitBoost(nil, &x, len(y), x.Cols, y)
}

func validateBoostCSR(x CSR, n int) error {
	if len(x.RowPtr)-1 != n || uint64(n) > math.MaxInt32 || uint64(x.Cols) > math.MaxUint32 {
		return fmt.Errorf("classic: invalid CSR boosting dimensions")
	}
	_, err := x.validate()
	return err
}

func boostGrower(cfg gbmConfig, x [][]float64, csr *CSR, n, d int, classifier bool) gbmGrower {
	if csr == nil {
		return newGBMGrower(cfg, x, n, d)
	}
	if len(csr.Values)/n == d {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = csr.Values[i*d:][:d:d]
		}
		return newGBMGrower(cfg, rows, n, d)
	}
	if classifier && n >= gbmRadixCutoff && d <= 1<<15 && n <= (4<<20)/d && cfg.maxDepth <= 8 {
		if b := binaryBoostCSR(cfg, *csr); b != nil {
			return b
		}
	}
	if cfg.histBins > 0 {
		return newSparseHistogram(cfg, nil, *csr)
	}
	return newSparseBoost(cfg, nil, *csr)
}

// Tied classification gains can force repeated ordered scans.
// Construct the two-bin kernel's codes directly, capped at 8 MiB.
func binaryBoostCSR(cfg gbmConfig, x CSR) gbmGrower {
	n, d := len(x.RowPtr)-1, x.Cols
	for _, v := range x.Values {
		if v != 1 && math.Float64bits(v) != 0 {
			return nil
		}
	}
	codes := make([]uint16, n*d)
	counts := make([]int, d)
	for i := range n {
		q := x.row(i)
		for h, f := range q.cols {
			if q.vals[h] != 0 {
				codes[i*d+f] = 1
				counts[f]++
			}
		}
	}
	edges := make([][]float64, d)
	cuts := make([]float64, d)
	if cfg.histBins > 0 {
		// A quantile threshold of zero exists only if the first
		// requested rank is among the zeros. Otherwise the column is
		// constant in bin space, including for feature-zero totals.
		for f, ones := range counts {
			if ones > 0 && n/max(2, cfg.histBins) < n-ones {
				edges[f] = cuts[f:][:1:1]
			} else if ones > 0 {
				for i := range n {
					codes[i*d+f] = 0
				}
			}
		}
		hist := make([][]histBin, cfg.maxDepth)
		for i := range hist {
			hist[i] = make([]histBin, d*2)
		}
		return &histBuilder{n: n, d: d, nbins: 2, maxDepth: cfg.maxDepth, minLeaf: cfg.minSamplesLeaf, newton: cfg.newton,
			binned: codes, edges: edges, hist: hist, idxbuf: make([]int, n), contrib: make([]float64, n), leafSums: make([]float64, 2)}
	}
	for f := range d {
		cuts[f] = .5
		edges[f] = cuts[f:][:1:1]
	}
	first := make([]uint8, n)
	for i := range n {
		row := codes[i*d:][:d]
		first[i] = uint8(row[0])
		for j := range row {
			row[j] += uint16(2 * j)
		}
	}
	return &pairGrower{first: first, orderedGrower: newOrderedGrower(cfg, n, d, codes, edges, 2, 1)}
}

func (q csrRow) boostValue(feature int) float64 {
	if j, ok := slices.BinarySearch(q.cols, feature); ok {
		return q.vals[j]
	}
	return 0
}

func (node *gbmNode) predictCSR(q csrRow) float64 {
	for !node.leaf {
		if q.boostValue(node.feature) <= node.threshold {
			node = node.left
		} else {
			node = node.right
		}
	}
	return node.value
}

func (t *gbmShallow) predictCSR(q csrRow) float64 {
	p := 0
	for range 3 {
		v := q.boostValue(t.features[p])
		threshold := t.thresholds[p]
		p = 2*p + 1
		if !(v <= threshold) {
			p++
		}
	}
	return t.leaves[p-7]
}

// PredictCSR predicts values for compressed sparse queries.
func (m *GradientBoostingRegressor) PredictCSR(x CSR) ([]float64, error) {
	return boostScoresCSR(x, m.fitted, m.nFeat, m.init, m.cfg.learningRate, m.trees, m.packed)
}

// PredictProbaCSR returns P(y=1) for each compressed sparse query.
func (m *GradientBoostingClassifier) PredictProbaCSR(x CSR) ([]float64, error) {
	scores, err := boostScoresCSR(x, m.fitted, m.nFeat, m.init, m.cfg.learningRate, m.trees, m.packed)
	for i, s := range scores {
		scores[i] = sigmoid(s)
	}
	return scores, err
}

// PredictCSR returns the predicted binary labels for compressed sparse queries.
func (m *GradientBoostingClassifier) PredictCSR(x CSR) ([]int, error) {
	scores, err := boostScoresCSR(x, m.fitted, m.nFeat, m.init, m.cfg.learningRate, m.trees, m.packed)
	if err != nil {
		return nil, err
	}
	return boostLabels(scores), nil
}

func boostScoresCSR(x CSR, fitted bool, d int, init, lr float64, trees []*gbmTree, packed []gbmShallow) ([]float64, error) {
	if !fitted || x.Cols != d {
		return nil, fmt.Errorf("classic: boosting needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	n := len(x.RowPtr) - 1
	out := make([]float64, n)
	if n == 0 {
		return out, nil
	}
	var projection *boostProjection
	cached := false
	count := len(trees) + len(packed)
	wide := n >= 64 && d > 2048 && len(x.Values)/n <= 128
	// Short worker ranges cannot amortize building independent
	// caches for a long ensemble, especially with native packed walks.
	serial := serialForest(n, count)
	reuse := n >= 512 && d >= 64 && len(x.Values)/n <= 16 && count >= 8 && count <= n/16
	if gbmNativePrefix && !serial && len(packed) > 16 && count > n/64 {
		reuse = false
	}
	if (wide || reuse) && count >= 4 && count <= 256 {
		p := boostProjectionPool.Get().(*boostProjection)
		defer boostProjectionPool.Put(p)
		if p.prepare(trees, packed) {
			cached = reuse && p.sparseQueries(x) && p.intervals()
			if wide || cached {
				projection = p
			}
		}
	}
	work := func(lo, hi int) {
		if cached {
			projection.cached(x, lo, hi, out, init, lr)
			return
		}
		if projection != nil {
			projection.score(x, lo, hi, out, init, lr)
			return
		}
		// Canonical full rows already occupy contiguous dense storage.
		if len(x.Values)/n == d {
			var tile [32][]float64
			for i := lo; i < hi; i += len(tile) {
				rows := tile[:min(len(tile), hi-i)]
				for j := range rows {
					rows[j] = x.Values[(i+j)*d:][:d:d]
				}
				gbmScoreRows(init, lr, trees, packed, rows, out[i:i+len(rows)])
			}
			return
		}
		if d <= 2048 && hi-lo >= 4 && len(trees)+len(packed) >= 4 {
			forestSparseTiles(x, out, lo, hi, func(rows [][]float64, dst []float64) { gbmScoreRows(init, lr, trees, packed, rows, dst) })
			return
		}
		for i := lo; i < hi; i++ {
			q := x.row(i)
			s := init
			for _, tree := range trees {
				s += lr * tree.root.predictCSR(q)
			}
			for j := range packed {
				s += lr * packed[j].predictCSR(q)
			}
			out[i] = s
		}
	}
	if serial || (cached && n <= 2048 && len(packed) > 0 && count <= 16) {
		work(0, n)
	} else {
		parallel.Rows(n, work)
	}
	return out, nil
}
