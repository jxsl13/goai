package classic

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

// ForestOption configures a [RandomForestClassifier] or [RandomForestRegressor]
// (functional-options idiom, §C12).
type ForestOption func(*forestConfig)

// forestConfig holds the ensemble hyper-parameters plus the per-tree settings
// forwarded to each member.
type forestConfig struct {
	nTrees      int
	seed        int64
	maxFeatures int // features per split; 0 ⇒ √d (classify) or d/3 (regress)
	tree        cartConfig
}

func defaultForestConfig(regression bool) forestConfig {
	return forestConfig{nTrees: 100, seed: 0, maxFeatures: 0, tree: defaultTreeConfig(regression)}
}

// WithNumTrees sets the number of trees in the ensemble (default 100). Values <1
// are clamped to 1.
func WithNumTrees(n int) ForestOption {
	return func(c *forestConfig) {
		if n < 1 {
			n = 1
		}
		c.nTrees = n
	}
}

// WithSeed sets the random seed controlling bootstrap sampling and per-split
// feature subsampling, making Fit fully deterministic.
func WithSeed(s int64) ForestOption { return func(c *forestConfig) { c.seed = s } }

// WithMaxFeatures sets how many features are considered at each split. 0 (the
// default) selects √d for classification and d/3 for regression — the classic
// Breiman 2001 defaults (§C18, §C21). Values are clamped to [1, d] at Fit time.
func WithMaxFeatures(m int) ForestOption { return func(c *forestConfig) { c.maxFeatures = m } }

// WithForestMaxDepth caps the depth of every tree in the forest (see
// [WithMaxDepth]). Default unlimited.
func WithForestMaxDepth(d int) ForestOption { return func(c *forestConfig) { c.tree.maxDepth = d } }

// WithForestMinSamplesLeaf sets the per-leaf minimum for every tree (see
// [WithMinSamplesLeaf]). Default 1.
func WithForestMinSamplesLeaf(n int) ForestOption {
	return func(c *forestConfig) {
		if n < 1 {
			n = 1
		}
		c.tree.minSamplesLeaf = n
	}
}

// WithForestCriterion selects the classification impurity for every tree
// ([Gini] or [Entropy]); ignored by the regressor. See [WithCriterion].
func WithForestCriterion(cr Criterion) ForestOption {
	return func(c *forestConfig) { c.tree.criterion = cr }
}

// resolveMaxFeatures returns the per-split feature count, applying the default
// (√d classify / d/3 regress) and clamping to [1, d].
func resolveMaxFeatures(m, d int, regression bool) int {
	if m <= 0 {
		if regression {
			m = d / 3
		} else {
			m = int(math.Sqrt(float64(d)))
		}
	}
	if m < 1 {
		m = 1
	}
	if m > d {
		m = d
	}
	return m
}

// Claim each tree together with its bootstrap draws and split seed.
// Only the draw sequence is serialized. The worker keeps its sample
// indices until the fit completes and then reuses them for its next tree.
func (cfg forestConfig) fitTrees(x [][]float64, yi []int, yf []float64, classes, d int) []forestTree {
	n, nt := len(x), cfg.nTrees
	regression := yf != nil
	cfg.tree.maxFeatures = resolveMaxFeatures(cfg.maxFeatures, d, regression)
	ranks := makeForestRanks(x, nt, cfg.tree.maxFeatures)
	trees := make([]forestTree, nt)
	rng := lcg{state: seedState(cfg.seed)}
	var mu sync.Mutex
	next := 0
	parallel.Rows(min(nt, runtime.GOMAXPROCS(0)), func(_, _ int) {
		gb := gatherPool.Get().(*gatherBuf)
		defer func() {
			clear(gb.bx)
			gatherPool.Put(gb)
		}()
		gb.sample = grownTo(gb.sample, n)
		for {
			mu.Lock()
			if next >= nt {
				mu.Unlock()
				return
			}
			t := next
			next++
			for i := range gb.sample {
				gb.sample[i] = rng.intn(n)
			}
			seed := rng.next()
			mu.Unlock()

			b := cartBuilder{
				cfg: cfg.tree, nClasses: classes, regression: regression,
				ranks: ranks, sample: gb.sample, rng: &lcg{state: nonzero(seed)},
			}
			if regression {
				b.x, b.yf = gb.takeFloat(x, yf, gb.sample)
			} else {
				b.x, b.yi = gb.take(x, yi, gb.sample)
			}
			trees[t] = b.buildForestTree(n, d)
		}
	})
	return trees
}

// --- classifier ---------------------------------------------------------------

// RandomForestClassifier is an ensemble of CART classification trees (Breiman,
// "Random Forests", 2001, §C18). Each tree is fit on a bootstrap sample of the
// rows (sampled with replacement) and considers only a random √d-sized subset of
// features at each split; Predict takes a majority vote across the trees.
//
// Bagging plus feature subsampling decorrelates the trees, so the averaged
// prediction has lower variance than a single deep tree on noisy data. Fitting
// is deterministic given the seed ([WithSeed]).
type RandomForestClassifier struct {
	trees    []forestTree
	classes  []int
	nFeature int
	cfg      forestConfig
}

// NewRandomForestClassifier constructs an unfitted forest. Defaults: 100 trees,
// √d features per split, [Gini] impurity, unlimited depth. Configure with
// [WithNumTrees], [WithSeed], [WithMaxFeatures], [WithForestMaxDepth],
// [WithForestMinSamplesLeaf] and [WithForestCriterion].
func NewRandomForestClassifier(opts ...ForestOption) *RandomForestClassifier {
	cfg := defaultForestConfig(false)
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.tree.criterion == MSE {
		cfg.tree.criterion = Gini
	}
	return &RandomForestClassifier{cfg: cfg}
}

// Fit trains the ensemble on X[n][d] and integer labels y[n]. Errors on empty or
// mismatched input.
func (m *RandomForestClassifier) Fit(x [][]float64, y []int) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	classes, indices := encodeLabels(y)
	m.trees = m.cfg.fitTrees(x, indices, nil, len(classes), d)
	m.classes = classes
	m.nFeature = d
	return nil
}

// Predict returns the majority-vote label for each row of X. Ties break to the
// lowest label. Errors before Fit or on a width mismatch.
func (m *RandomForestClassifier) Predict(x [][]float64) ([]int, error) {
	if m.trees == nil {
		return nil, fmt.Errorf("classic: RandomForestClassifier.Predict before Fit")
	}
	for i, row := range x {
		if len(row) != m.nFeature {
			return nil, fmt.Errorf("classic: row %d width %d, want %d", i, len(row), m.nFeature)
		}
	}
	out := make([]int, len(x))
	nw := runtime.GOMAXPROCS(0)
	if nw > len(x) {
		nw = len(x)
	}
	if nw <= 1 || len(x)*len(m.trees) < 1<<13 {
		votes := make([]int, len(m.classes))
		for i := range x {
			out[i] = m.vote(x[i], votes)
		}
		return out, nil
	}
	// Workers claim blocks to balance different tree depths and core speeds.
	const grain = 64
	width := 1
	if len(m.classes) > 2 {
		// Walking one tree for several rows improves locality on multiclass
		// batches. Limit the extra per-worker scratch to 256 vote counters.
		width = max(1, min(16, 256/len(m.classes)))
	}
	var next atomic.Int64
	parallel.Rows(nw, func(_, _ int) {
		//perfscan:ignore PS6008 one vote buffer per worker, reused across claimed rows
		votes := make([]int, width*len(m.classes))
		for {
			lo := int(next.Add(grain)) - grain
			if lo >= len(x) {
				return
			}
			hi := min(lo+grain, len(x))
			if width > 1 {
				for ; lo+width <= hi; lo += width {
					m.voteRows(x[lo:lo+width], out[lo:lo+width], votes)
				}
			}
			for i := lo; i < hi; i++ {
				out[i] = m.vote(x[i], votes[:len(m.classes)])
			}
		}
	})
	return out, nil
}

// vote counts indices in the sorted class space shared by every bootstrap tree.
func (m *RandomForestClassifier) vote(row []float64, votes []int) int {
	clear(votes)
	majority := len(m.trees)/2 + 1
	for _, tree := range m.trees {
		class := tree.predict(row).index
		votes[class]++
		if votes[class] == majority {
			return m.classes[class]
		}
	}
	return m.classes[mostVotes(votes)]
}

func (m *RandomForestClassifier) voteRows(x [][]float64, out, votes []int) {
	clear(votes)
	k := len(m.classes)
	for _, tree := range m.trees {
		i := 0
		for ; i+4 <= len(x); i += 4 {
			a, b, c, d := tree.four(x[i:])
			votes[i*k+a.index]++
			votes[(i+1)*k+b.index]++
			votes[(i+2)*k+c.index]++
			votes[(i+3)*k+d.index]++
		}
		for ; i < len(x); i++ {
			votes[i*k+tree.predict(x[i]).index]++
		}
	}
	for i := range x {
		out[i] = m.classes[mostVotes(votes[i*k:(i+1)*k])]
	}
}

// mostVotes resolves ties in favor of the first (lowest) class.
func mostVotes(votes []int) int {
	best := 0
	for i := 1; i < len(votes); i++ {
		if votes[i] > votes[best] {
			best = i
		}
	}
	return best
}

// --- regressor ----------------------------------------------------------------

// RandomForestRegressor is an ensemble of CART regression trees (Breiman 2001,
// §C18). Each tree is fit on a bootstrap sample and considers a random d/3-sized
// feature subset at each split; Predict averages the tree outputs.
type RandomForestRegressor struct {
	trees    []forestTree
	nFeature int
	cfg      forestConfig
}

// NewRandomForestRegressor constructs an unfitted forest. Defaults: 100 trees,
// d/3 features per split, [MSE] impurity, unlimited depth. Configure with
// [WithNumTrees], [WithSeed], [WithMaxFeatures], [WithForestMaxDepth] and
// [WithForestMinSamplesLeaf].
func NewRandomForestRegressor(opts ...ForestOption) *RandomForestRegressor {
	cfg := defaultForestConfig(true)
	for _, o := range opts {
		o(&cfg)
	}
	cfg.tree.criterion = MSE
	return &RandomForestRegressor{cfg: cfg}
}

// Fit trains the ensemble on X[n][d] and real targets y[n]. Errors on empty or
// mismatched input.
func (m *RandomForestRegressor) Fit(x [][]float64, y []float64) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	m.trees = m.cfg.fitTrees(x, nil, y, 0, d)
	m.nFeature = d
	return nil
}

// Predict returns the averaged prediction across the trees for each row of X.
// Errors before Fit or on a width mismatch.
func (m *RandomForestRegressor) Predict(x [][]float64) ([]float64, error) {
	if m.trees == nil {
		return nil, fmt.Errorf("classic: RandomForestRegressor.Predict before Fit")
	}
	for i, row := range x {
		if len(row) != m.nFeature {
			return nil, fmt.Errorf("classic: row %d width %d, want %d", i, len(row), m.nFeature)
		}
	}
	out := make([]float64, len(x))
	// Walk one tree over a short block before moving on. Each row
	// still sees its trees in ascending order, with the same final division.
	work := func(lo, hi int) {
		for start := lo; start < hi; start += 32 {
			end := min(start+32, hi)
			rows, values := x[start:end], out[start:end]
			for _, tree := range m.trees {
				i := 0
				for ; i+4 <= len(rows); i += 4 {
					a, b, c, d := tree.four(rows[i:])
					values[i] += a.value
					values[i+1] += b.value
					values[i+2] += c.value
					values[i+3] += d.value
				}
				for ; i < len(rows); i++ {
					values[i] += tree.predict(rows[i]).value
				}
			}
			for i := range values {
				values[i] /= float64(len(m.trees))
			}
		}
	}
	if len(x)*len(m.trees) < 1<<13 || runtime.GOMAXPROCS(0) == 1 {
		work(0, len(x))
	} else {
		parallel.Rows(len(x), work)
	}
	return out, nil
}

// --- helpers ------------------------------------------------------------------

// parallelBuild runs work(t) for t in [0,n) across a bounded pool of
// GOMAXPROCS workers. Each invocation is independent and must write only its own
// data (e.g. trees[t]); parallelBuild adds no shared mutable state beyond the
// first-error latch. It returns the first error reported by any worker (after
// all workers drain), or nil.
//
//perfscan:ignore PS3048,PS3061 gather pointer-copy, Fit bootstrap setup | same gather setup, row-header copy
func parallelBuild(n int, work func(t int) error) error {
	if n <= 0 {
		return nil
	}
	workers := runtime.GOMAXPROCS(0)
	if workers > n {
		workers = n
	}
	if workers < 1 {
		workers = 1
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	run := func(t int) {
		if err := work(t); err != nil {
			mu.Lock()
			if firstErr == nil {
				firstErr = err
			}
			mu.Unlock()
		}
	}
	// NO QUEUE WHEN THERE IS NOTHING TO QUEUE. The channel below exists so more jobs than
	// workers can be handed out one at a time, and it is pure cost when n <= workers — which is
	// how the tree builders use this helper: they call it with exactly one job per chunk, once
	// per NODE, thousands of times per fit. An unbuffered send is a rendezvous, so that path
	// paid two handoffs per job on top of the goroutine. A GBM fit spent 95.6% of its profile
	// samples in pthread_cond_wait, pthread_cond_signal and usleep against 1.75% in the split
	// scan itself.
	if n <= workers {
		for t := 0; t < n; t++ {
			wg.Add(1)
			go func(t int) {
				defer wg.Done()
				run(t)
			}(t)
		}
		wg.Wait()
		return firstErr
	}
	jobs := make(chan int)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range jobs {
				run(t)
			}
		}()
	}
	for t := 0; t < n; t++ {
		jobs <- t
	}
	close(jobs)
	wg.Wait()
	return firstErr
}

// seedState maps a user seed to a nonzero LCG state (xorshift needs nonzero).
func seedState(seed int64) uint64 {
	s := uint64(seed)*2862933555777941757 + 3037000493
	if s == 0 {
		s = 0x9e3779b97f4a7c15
	}
	return s
}

// gatherBuf is one tree's row-pointer and label scratch, recycled across trees.
type gatherBuf struct {
	sample []int
	bx     [][]float64
	by     []int
	byf    []float64
}

var gatherPool = sync.Pool{New: func() any { return &gatherBuf{} }}

// take fills the buffer with the rows idx selects and returns views of exactly that length.
// Both slices are written at every position, so nothing survives from the previous tree.
func (g *gatherBuf) take(x [][]float64, y []int, idx []int) ([][]float64, []int) {
	if cap(g.bx) < len(idx) {
		g.bx = make([][]float64, len(idx))
	}
	if cap(g.by) < len(idx) {
		g.by = make([]int, len(idx))
	}
	bx, by := g.bx[:len(idx)], g.by[:len(idx)]
	for i, j := range idx {
		bx[i] = x[j]
		by[i] = y[j]
	}
	return bx, by
}

// takeFloat is take for a float target. It keeps its own label buffer rather than reinterpreting
// the integer one, so a buffer recycled between a classifier and a regressor cannot alias.
func (g *gatherBuf) takeFloat(x [][]float64, y []float64, idx []int) ([][]float64, []float64) {
	if cap(g.bx) < len(idx) {
		g.bx = make([][]float64, len(idx))
	}
	if cap(g.byf) < len(idx) {
		g.byf = make([]float64, len(idx))
	}
	bx, by := g.bx[:len(idx)], g.byf[:len(idx)]
	for i, j := range idx {
		bx[i] = x[j]
		by[i] = y[j]
	}
	return bx, by
}
