package classic

import (
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// KNNMetric selects the distance function a k-nearest-neighbours estimator uses
// to measure how far apart two feature vectors are (Cover & Hart, "Nearest
// Neighbor Pattern Classification", IEEE Trans. Information Theory 1967, §C18).
type KNNMetric int

const (
	// KNNEuclidean is the straight-line (L2) distance √Σ(aᵢ−bᵢ)² — the default,
	// matching scikit-learn's metric="minkowski" with p=2.
	KNNEuclidean KNNMetric = iota
	// KNNManhattan is the city-block (L1) distance Σ|aᵢ−bᵢ| (scikit-learn p=1).
	KNNManhattan
)

// KNNWeights selects how the k neighbours are combined into a prediction.
type KNNWeights int

const (
	// KNNUniform gives every one of the k neighbours an equal vote (the default,
	// matching scikit-learn weights="uniform").
	KNNUniform KNNWeights = iota
	// KNNDistance weights each neighbour by the inverse of its distance, so closer
	// neighbours count more (scikit-learn weights="distance"). A query that
	// coincides exactly with training points (distance 0) is decided by those
	// exact matches alone.
	KNNDistance
)

// KNNOption configures a [KNNClassifier] or [KNNRegressor]. Options follow the
// functional-options idiom (§C12) and are prefixed WithKNN* so they never
// collide with the other classic estimators' option namespaces.
type KNNOption func(*knnConfig)

// knnConfig holds the shared hyper-parameters of a k-NN estimator.
type knnConfig struct {
	k       int
	weights KNNWeights
	metric  KNNMetric
}

func defaultKNNConfig() knnConfig {
	return knnConfig{k: 5, weights: KNNUniform, metric: KNNEuclidean}
}

// WithKNNK sets the number of nearest neighbours k consulted per prediction
// (default 5, matching scikit-learn's n_neighbors). k must be ≥1 and ≤ the
// number of training samples; values <1 are clamped to 1.
func WithKNNK(k int) KNNOption {
	return func(c *knnConfig) {
		if k < 1 {
			k = 1
		}
		c.k = k
	}
}

// WithKNNWeights selects uniform (default) or inverse-distance neighbour
// weighting. See [KNNWeights].
func WithKNNWeights(w KNNWeights) KNNOption { return func(c *knnConfig) { c.weights = w } }

// WithKNNMetric selects the distance function ([KNNEuclidean] default or
// [KNNManhattan]). See [KNNMetric].
func WithKNNMetric(m KNNMetric) KNNOption { return func(c *knnConfig) { c.metric = m } }

// ballMetricOf maps a KNNMetric onto the ball tree's metric enum.
func ballMetricOf(m KNNMetric) ballMetric {
	if m == KNNManhattan {
		return ballL1
	}
	return ballL2
}

// knnDist returns the distance between a and b under the given metric.
func knnDist(a, b []float64, metric KNNMetric) float64 {
	switch metric {
	case KNNManhattan:
		var s float64
		//perfscan:ignore PS3010 knnDist: tiny-n brute-force fallback (n<=leafSize); memory-streaming distance
		for i := range a {
			s += math.Abs(a[i] - b[i])
		}
		return s
	default: // KNNEuclidean
		var s float64
		for i := range a {
			d := a[i] - b[i]
			s += d * d
		}
		return math.Sqrt(s)
	}
}

// neighbour is a (distance, training-index) pair used to rank candidates.
type neighbour struct {
	dist float64
	idx  int
}

// nearest returns the cfg.k nearest training rows to row, ranked by ascending
// distance with ties broken by ascending training index ("first-seen", the
// deterministic reduction of scikit-learn's stable neighbour order). It assumes
// Fit has validated that k ≤ len(x).
func nearest(x [][]float64, row []float64, cfg knnConfig) []neighbour {
	cand := make([]neighbour, len(x))
	for i := range x {
		//perfscan:ignore PS3073 nearest() only runs on tiny-n fallback; ball-tree is prod path
		cand[i] = neighbour{dist: knnDist(x[i], row, cfg.metric), idx: i}
	}
	//perfscan:ignore PS3002,PS3006,PS6009 sort in nearest(): tiny-n fallback, dim-sized slice not vocab | sort-all-take-k but tiny-n (n<=leafSize) fallb
	sort.Slice(cand, func(a, b int) bool {
		if cand[a].dist != cand[b].dist {
			return cand[a].dist < cand[b].dist
		}
		return cand[a].idx < cand[b].idx
	})
	return cand[:cfg.k]
}

// knnWeights turns the chosen neighbours' distances into combination weights,
// mirroring scikit-learn's _get_weights: uniform ⇒ all 1; distance ⇒ 1/dist,
// except that when any neighbour sits at distance 0 those exact matches take
// weight 1 and all others weight 0 (avoids a division by zero and reproduces
// sklearn's exact-match rule).
func knnWeightsInto(nb []neighbour, w KNNWeights, s *knnScratch) []float64 {
	if cap(s.w) < len(nb) {
		s.w = make([]float64, len(nb))
	}
	out := s.w[:len(nb)]
	if w == KNNUniform {
		for i := range out {
			out[i] = 1
		}
		return out
	}
	exact := false
	for _, n := range nb {
		if n.dist == 0 {
			exact = true
			break
		}
	}
	for i, n := range nb {
		switch {
		case exact && n.dist == 0:
			out[i] = 1
		case exact:
			out[i] = 0
		default:
			out[i] = 1 / n.dist
		}
	}
	return out
}

type knnSearch func(query []float64, scratch *knnScratch) []neighbour

type knnIndex struct {
	search knnSearch
	packed *packedKNN
	sparse *csrKNN
}

func newKNNSearch(x [][]float64, cfg knnConfig) knnIndex {
	// Short Euclidean vectors already fit the byte dot-product kernel,
	// which can process three queries together.
	if knnLaneBits == 8 && knnPackedAvailable && cfg.metric == KNNEuclidean && cfg.k <= knnTile && len(x[0]) <= 32 {
		return newMetricKNNSearch(x, cfg)
	}
	if search := newBinaryKNNSearch(x, cfg); search != nil {
		return knnIndex{search: search}
	}
	return newMetricKNNSearch(x, cfg)
}

func newMetricKNNSearch(x [][]float64, cfg knnConfig) knnIndex {
	if len(x) >= 256 && len(x[0]) >= 96 && len(x[0]) <= binaryMaxFeatures {
		if a := compressSparseRows(x); a != nil {
			index := newCSRNeighbors(*a, cfg)
			fallback := sync.OnceValue(func() *ballTree { return newBallTree(x, ballMetricOf(cfg.metric), true) })
			search := index.search
			index.search = func(q []float64, s *knnScratch) []neighbour {
				if result := search(q, s); result != nil {
					return result
				}
				return fallback().kNNInto(q, cfg.k, &s.h)
			}
			return index
		}
	}

	if search := newKDSearch(x, cfg); search != nil {
		return knnIndex{search: search}
	}
	if search := newManhattanSearch(x, cfg); search != nil {
		return knnIndex{search: search}
	}
	if p := newPackedKNNSearch(x, cfg); p != nil {
		return knnIndex{search: p.nearest, packed: p}
	}
	if tree := buildBallTree(x, ballMetricOf(cfg.metric)); tree != nil {
		return knnIndex{search: func(q []float64, s *knnScratch) []neighbour {
			return tree.kNNInto(q, cfg.k, &s.h)
		}}
	}
	return knnIndex{search: func(q []float64, s *knnScratch) []neighbour {
		// Avoid a fresh candidate array and a full sort for each tiny query.
		// Leave the original sort in charge of unordered distances.
		s.h.reset(cfg.k)
		for i, row := range x {
			dist := knnDist(row, q, cfg.metric)
			if math.IsNaN(dist) {
				return nearest(x, q, cfg)
			}
			s.h.consider(neighbour{dist, i})
		}
		return s.h.ranked()
	}}
}

// --- classifier ---------------------------------------------------------------

// KNNClassifier is a k-nearest-neighbours classifier (Cover & Hart 1967, §C18).
// Fit retains the training rows and prepares a search index for larger sets.
// Predict finds the k closest training rows to each query, tallies their
// class votes and returns the winner.
//
// Ties in the majority vote break to the lowest class label — the deterministic
// reduction of numpy.argmax over scikit-learn's sorted classes_, so predictions
// match scikit-learn's KNeighborsClassifier exactly on tie-free data.
//
// # For AI practitioners
//
// Construct with [NewKNNClassifier] and any WithKNN* options, then
// [KNNClassifier.Fit] then [KNNClassifier.Predict] (or [KNNClassifier.PredictProba]
// for the vote-share distribution). k trades bias against variance: k=1 memorises
// the training set (perfect train recall, high variance), while a larger k
// smooths the decision boundary. Pick the distance with [WithKNNMetric] and
// inverse-distance voting with [WithKNNWeights].
//
// # For everyone else
//
// To label a new point, k-NN looks at the handful of training points nearest to
// it and lets them vote: the most common label among those neighbours wins.
// There is no training beyond remembering the examples — all the work happens at
// prediction time.
type KNNClassifier struct {
	cfg     knnConfig
	yi      []int // class index per training row (into classes)
	classes []int // sorted distinct labels
	nFeat   int
	knnIndex
	fitted bool
}

// NewKNNClassifier constructs an unfitted classifier. Defaults match
// scikit-learn: k=5, uniform weights, Euclidean distance.
func NewKNNClassifier(opts ...KNNOption) *KNNClassifier {
	cfg := defaultKNNConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &KNNClassifier{cfg: cfg}
}

// Fit stores the training set X[n][d] with integer labels y[n]. The sorted
// distinct labels define the classes and Predict returns labels from that set.
// It errors on empty, ragged or mismatched input, or when k exceeds n.
func (m *KNNClassifier) Fit(x [][]float64, y []int) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	if m.cfg.k > len(x) {
		return fmt.Errorf("classic: knn k=%d exceeds n=%d training samples", m.cfg.k, len(x))
	}
	classes, yi := encodeLabels(y)
	m.yi = yi
	m.classes = classes
	m.nFeat = d
	m.knnIndex = newKNNClassifierSearch(x, m.cfg)
	m.fitted = true
	return nil
}

// knnParallelRows runs body over the n query rows chunk-parallel across GOMAXPROCS. Each
// query reads the fitted index and training data and allocates its own result
// (the tree is concurrency-safe — the same property DBSCAN.Fit relies on), and body writes
// only its own out index, so the result is bit-identical to the serial loop. Serial below a
// small work threshold. Callers pre-validate row widths.
//
//perfscan:ignore PS6021 classic-ML Predict, per-row small alloc; not DL hot path
func knnParallelRows(n int, body func(i int)) {
	knnParallelChunks(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			body(i)
		}
	})
}

// knnParallelChunks is the chunking knnParallelRows and predictRows share. It hands
// each worker its whole [lo, hi) range rather than one index at a time, which is what lets a
// query loop allocate its buffers ONCE per chunk instead of once per row.
//
//perfscan:ignore PS3048,PS3061 Predict per-row vote/argmax over few classes; ball-tree routed | Predict per-row small work; not inference hot
func knnParallelChunks(n int, body func(lo, hi int)) {
	nw := runtime.GOMAXPROCS(0)
	if nw <= 1 || n < 64 {
		body(0, n)
		return
	}
	parallel.Rows(n, body)
}

// knnScratch is the buffer set one worker reuses across every query in its chunk: the k-best
// heap's backing array, the neighbour weights, and the per-class vote sums.
//
// A query needs all three and none of them outlive it, so allocating them per row put nine
// allocations on the path of every single prediction. Reusing them is invisible to the result
// because each worker owns its scratch and every buffer is fully overwritten before it is read
// — the heap is truncated to zero length, the weights are written for all len(nb) entries, and
// the scores are explicitly cleared.
type knnScratch struct {
	correction []float64
	marks      []uint32
	generation uint32
	query      csrRow

	h            knnHeap
	queryCodes   []knnWord
	packedScores []int32
	histogram    []int
	triple       [3]knnHeap
	w            []float64
	scores       []float64
}

// classScores returns a cleared per-class accumulator of width n.
func (s *knnScratch) classScores(n int) []float64 {
	if cap(s.scores) < n {
		s.scores = make([]float64, n)
	}
	s.scores = s.scores[:n]
	clear(s.scores)
	return s.scores
}

// Each worker owns a scratch until all its queries finish. Nothing in
// the pool points into a fitted model, a query or a returned result.
var knnScratchPool = sync.Pool{New: func() any { return new(knnScratch) }}

// Consume each ranked slice before its worker reuses the heap.
// Short batches and rejected triples take the ordinary single-row path.
func (index knnIndex) predictRows(x [][]float64, body func(i int, nb []neighbour, s *knnScratch)) {
	n := len(x)
	if n == 0 {
		return
	}
	knnParallelChunks(n, func(lo, hi int) {
		s := knnScratchPool.Get().(*knnScratch)
		i := lo
		if p := index.packed; p != nil && p.useTriples() {
			for ; i+3 <= hi; i += 3 {
				if p.nearestThree(x[i:i+3], s) {
					for j := range 3 {
						body(i+j, s.triple[j].ranked(), s)
					}
				} else {
					for j := range 3 {
						body(i+j, index.search(x[i+j], s), s)
					}
				}
			}
		}
		for ; i < hi; i++ {
			body(i, index.search(x[i], s), s)
		}
		// Don't pin the scratch of an unusually large k or class count.
		s.release()
	})
}

// accumulate adds votes to an initially zero row in neighbor order.
func (m *KNNClassifier) accumulate(scores []float64, nb []neighbour, s *knnScratch) {
	if m.cfg.weights == KNNUniform {
		for _, n := range nb {
			scores[m.yi[n.idx]]++
		}
		return
	}
	w := knnWeightsInto(nb, m.cfg.weights, s)
	for i, n := range nb {
		scores[m.yi[n.idx]] += w[i]
	}
}

// For sparse votes with a small k, tally only the labels represented
// among the neighbors. Ties still go to the smallest class index.
func (m *KNNClassifier) sparseWinner(nb []neighbour, s *knnScratch) (int, bool) {
	var labels [16]int
	var totals [16]float64
	var weights []float64
	if m.cfg.weights != KNNUniform {
		weights = knnWeightsInto(nb, m.cfg.weights, s)
	}
	used, best, bestScore := 0, 0, 0.
	for i, n := range nb {
		weight := 1.
		if weights != nil {
			weight = weights[i]
			if math.IsNaN(weight) {
				return 0, false
			}
		}
		label := m.yi[n.idx]
		j := 0
		for j < used && labels[j] != label {
			j++
		}
		if j == used {
			labels[j] = label
			used++
		}
		totals[j] += weight
		if score := totals[j]; score > bestScore || score == bestScore && label < best {
			best, bestScore = label, score
		}
	}
	return best, true
}

func (m knnIndex) checkNeighbors(x [][]float64, d int) error {
	for i, row := range x {
		if len(row) != d {
			return fmt.Errorf("classic: row %d width %d, want %d", i, len(row), d)
		}
		if m.sparse != nil && m.sparse.direct && !finiteQuery(row) {
			return fmt.Errorf("classic: nonfinite query at row %d", i)
		}
	}
	return nil
}

// Predict returns the predicted label for each row of X. It errors if called
// before Fit or if a row's width does not match the training data.
func (m *KNNClassifier) Predict(x [][]float64) ([]int, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: KNNClassifier.Predict before Fit")
	}
	if err := m.checkNeighbors(x, m.nFeat); err != nil {
		return nil, err
	}
	out := make([]int, len(x))
	if b := compactQueries(x); b != nil {
		x = b.rows
		defer expandPredictions(b, out)
	}
	m.predictRows(x, func(i int, nb []neighbour, s *knnScratch) {
		out[i] = m.vote(nb, s)
	})
	return out, nil
}

func (m *KNNClassifier) vote(nb []neighbour, s *knnScratch) int {
	if len(nb) <= 16 && len(m.classes) > 4*len(nb) {
		if best, ok := m.sparseWinner(nb, s); ok {
			return m.classes[best]
		}
	}
	scores := s.classScores(len(m.classes))
	m.accumulate(scores, nb, s)
	best, bestScore := 0, math.Inf(-1)
	for c, s := range scores {
		if s > bestScore { // strict ⇒ lowest label wins ties
			bestScore, best = s, c
		}
	}
	return m.classes[best]
}

// PredictProba returns the vote-share distribution over classes for each row of
// X: the summed neighbour weights per class, normalised to sum to 1 (matching
// scikit-learn's predict_proba). It errors if called before Fit or on a width
// mismatch.
func (m *KNNClassifier) PredictProba(x [][]float64) ([][]float64, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: KNNClassifier.PredictProba before Fit")
	}
	if err := m.checkNeighbors(x, m.nFeat); err != nil {
		return nil, err
	}
	out := make([][]float64, len(x))
	width := len(m.classes)
	data := make([]float64, len(x)*width)
	b := compactQueries(x)
	if b != nil {
		x = b.rows
	}
	m.predictRows(x, func(i int, nb []neighbour, s *knnScratch) {
		p := data[i*width : (i+1)*width : (i+1)*width]
		m.probability(p, nb, s)
		out[i] = p
	})
	if b != nil {
		for i := len(b.index) - 1; i >= 0; i-- {
			p := data[i*width:][:width:width]
			copy(p, out[b.index[i]])
			out[i] = p
		}
		b.release()
	}
	return out, nil
}

func (m *KNNClassifier) probability(p []float64, nb []neighbour, s *knnScratch) {
	m.accumulate(p, nb, s)
	var total float64
	for _, v := range p {
		total += v
	}
	if total > 0 {
		for j := range p {
			p[j] /= total
		}
	} else {
		clear(p)
	}
}

// Classes returns a copy of the sorted distinct labels seen during Fit; column j
// of [KNNClassifier.PredictProba] corresponds to Classes()[j].
func (m *KNNClassifier) Classes() []int { return append([]int(nil), m.classes...) }

// --- regressor ----------------------------------------------------------------

// KNNRegressor is a k-nearest-neighbours regressor (Cover & Hart 1967, §C18).
// Fit stores the training set; Predict averages the target values of the k
// closest training rows — a plain mean under [KNNUniform], or an
// inverse-distance-weighted mean under [KNNDistance]. Matches scikit-learn's
// KNeighborsRegressor.
//
// # For AI practitioners
//
// Construct with [NewKNNRegressor] and any WithKNN* options, then
// [KNNRegressor.Fit] then [KNNRegressor.Predict]. As with the classifier, k=1
// interpolates the training targets exactly while larger k smooths the surface.
//
// # For everyone else
//
// To predict a number for a new point, k-NN averages the values of the nearest
// known points. Nothing is learned in advance — the neighbours are looked up
// fresh for each query.
type KNNRegressor struct {
	cfg   knnConfig
	y     []float64
	nFeat int
	knnIndex
	fitted bool
}

// NewKNNRegressor constructs an unfitted regressor. Defaults match scikit-learn:
// k=5, uniform weights, Euclidean distance.
func NewKNNRegressor(opts ...KNNOption) *KNNRegressor {
	cfg := defaultKNNConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &KNNRegressor{cfg: cfg}
}

// Fit stores the training set X[n][d] with real targets y[n]. It errors on
// empty, ragged or mismatched input, or when k exceeds n.
func (m *KNNRegressor) Fit(x [][]float64, y []float64) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	if m.cfg.k > len(x) {
		return fmt.Errorf("classic: knn k=%d exceeds n=%d training samples", m.cfg.k, len(x))
	}
	m.y = y
	m.nFeat = d
	m.knnIndex = newKNNSearch(x, m.cfg)
	m.fitted = true
	return nil
}

// Predict returns the predicted value for each row of X. It errors if called
// before Fit or if a row's width does not match the training data.
func (m *KNNRegressor) Predict(x [][]float64) ([]float64, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: KNNRegressor.Predict before Fit")
	}
	if err := m.checkNeighbors(x, m.nFeat); err != nil {
		return nil, err
	}
	out := make([]float64, len(x))
	if b := compactQueries(x); b != nil {
		x = b.rows
		defer expandPredictions(b, out)
	}
	m.predictRows(x, func(i int, nb []neighbour, s *knnScratch) {
		out[i] = m.average(nb, s)
	})
	return out, nil
}

func (m *KNNRegressor) average(nb []neighbour, s *knnScratch) float64 {
	w := knnWeightsInto(nb, m.cfg.weights, s)
	var num, den float64
	//perfscan:ignore PS3010 line out of range (file 387 lines); stale finding
	for j, n := range nb {
		num += w[j] * m.y[n.idx]
		den += w[j]
	}
	return num / den
}
