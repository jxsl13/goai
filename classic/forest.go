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
	soft        bool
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
func (cfg forestConfig) fitTrees(x [][]float64, csr *CSR, yi []int, yf []float64, classes, d int) *forest {
	n, nt := len(x), cfg.nTrees
	regression := yf != nil
	cfg.tree.maxFeatures = resolveMaxFeatures(cfg.maxFeatures, d, regression)
	var binary *cartBits
	var codes []uint64
	if regression {
		n = len(yf)
		if csr == nil {
			codes = regressionCodes(x)
			if codes == nil && n >= 128 && n <= 1<<24 && d >= 64 && d <= binaryMaxFeatures && nt >= 4 {
				csr = compressSparseRows(x)
				if csr != nil {
					defer releaseCompressedRows(csr)
				}
			}
		}
	} else if csr != nil {
		n = len(yi)
	} else {
		binary = newCartBits(x, classes)
		if binary == nil && n >= 128 && n <= 1<<26 && d >= 64 && d <= binaryMaxFeatures && nt >= 4 {
			csr = compressSparseRows(x)
			if csr != nil {
				defer releaseCompressedRows(csr)
			}
		}
		if binary != nil && nt >= 4 && cfg.tree.maxFeatures < d {
			binary.indexSparse(yi, d)
		}
	}
	var ranks *forestRanks
	var columns *forestColumns
	var bootstrap *bootstrapRanks
	if csr != nil {
		if !regression || cfg.tree.maxFeatures < d {
			columns = newForestColumns(*csr)
			if regression && x == nil {
				columns.negative = csrNegativeZeros(*csr)
			} else if regression && !screenRegressionTargets(yf) {
				// Dense compression drops signed zeros. Check once before
				// repeated exact splits, keeping dense access when necessary.
				if !forestNegativeZero(x) {
					x = nil
				}
			}
		} else if nt >= 2 && n >= treeRadixCutoff {
			bootstrap = rankBootstrap(*csr)
			if x != nil && !forestNegativeZero(x) {
				x = nil
			}
		}
	} else if binary == nil && codes == nil {
		ranks = makeForestRanks(x, nt, cfg.tree.maxFeatures)
	}
	trees := make([]forestTree, nt)
	var soft []leafVotes
	if cfg.soft && !regression {
		soft = make([]leafVotes, nt)
	}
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
		var sparse *sparseForestBuilder
		var reg *sparseRegForest
		var all *bootstrapWorker
		if bootstrap != nil {
			all = bootstrap.worker(n, cfg.tree, x != nil)
		} else if columns != nil && regression {
			reg = columns.regBuilder(cfg.tree, x, yf, *csr)
			defer reg.release()
		} else if columns != nil {
			sparse = columns.builder(cfg.tree, yi, classes)
			defer sparse.release()
		}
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

			if regression && csr != nil {
				if all != nil {
					trees[t] = all.build(bootstrap, *csr, x, yf, gb.sample)
				} else if reg != nil {
					trees[t] = reg.build(gb.sample, seed)
				} else {
					trees[t] = bootstrapRegTree(*csr, x, yf, gb.sample, cfg.tree)
				}
				continue
			}
			if sparse != nil {
				if soft != nil {
					sparse.soft = &soft[t]
				}
				trees[t] = sparse.build(gb.sample, seed)
				continue
			}
			b := cartBuilder{
				cfg: cfg.tree, nClasses: classes, regression: regression,
				binary: binary, ranks: ranks, sample: gb.sample, rng: &lcg{state: nonzero(seed)},
			}
			if regression {
				b.x, b.yf = gb.takeFloat(x, yf, gb.sample)
				b.regBits = newRegressionBits(codes, n, d)
			} else {
				b.x, b.yi = gb.take(x, yi, gb.sample)
				if soft != nil {
					b.soft = &soft[t]
				}
			}
			trees[t] = b.buildForestTree(n, d)
		}
	})
	if soft != nil {
		f := joinTrees(trees)
		f.soft = soft
		return f
	}
	if regression || classes >= 2 && classes <= 64 {
		if f := joinShallow(trees, cfg.tree.maxDepth); f != nil {
			return f
		}
	}
	return joinTrees(trees)
}

// --- classifier ---------------------------------------------------------------

// RandomForestClassifier is an ensemble of CART classification trees (Breiman,
// "Random Forests", 2001, §C18). Each tree is fit on a bootstrap sample of the
// rows (sampled with replacement) and considers only a random √d-sized subset of
// features at each split. Predict uses majority voting by default.
//
// Bagging plus feature subsampling decorrelates the trees, so the averaged
// prediction has lower variance than a single deep tree on noisy data. Fitting
// is deterministic given the seed ([WithSeed]).
type RandomForestClassifier struct {
	trees    *forest
	classes  []int
	nFeature int
	quick    bool // votes settle after few splits, see settlesQuickly
	cfg      forestConfig
}

// NewRandomForestClassifier constructs an unfitted forest. Defaults: 100 trees,
// √d features per split, [Gini] impurity, unlimited depth. Configure with
// [WithNumTrees], [WithSeed], [WithMaxFeatures], [WithForestMaxDepth],
// [WithForestMinSamplesLeaf], [WithForestCriterion] and [WithForestSoftVoting].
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
	m.trees = m.cfg.fitTrees(x, nil, indices, nil, len(classes), d)
	m.classes = classes
	m.nFeature = d
	m.quick = m.trees.soft == nil && m.settlesQuickly(x)
	return nil
}

// Predict returns the winning label for each row of X. Ties break to the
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
	if len(m.trees.roots) >= 16 && m.nFeature <= 8*len(m.trees.roots) {
		if b := compactQueries(x); b != nil {
			x = b.rows
			defer expandPredictions(b, out)
		}
	}
	if serialForest(len(x), len(m.trees.roots)) {
		m.vote(x, out[:len(x)])
	} else {
		forestRows(len(x), m.trees.depth != 0, func(lo, hi int) { m.vote(x[lo:hi], out[lo:hi]) })
	}
	return out, nil
}

// Dispatch small requests before constructing a closure that escapes
// into the worker pool.
func serialForest(n, trees int) bool {
	return n <= 1 || n*trees < 1<<13 || runtime.GOMAXPROCS(0) == 1
}

// forestRows gives work consecutive rows. Workers claim blocks to balance
// different tree depths and core speeds.
func forestRows(n int, levels bool, work func(lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), n)
	// Full blocks for large batches, smaller chunks for short requests.
	grain := max(1, min(walkBlock, n/(4*workers)))
	// Keep complete level or compact traversal groups in one worker.
	if levels {
		grain = (grain + 3) &^ 3
	} else if useRowGroups && n >= 32*workers {
		grain = max(32, (grain+15)&^15)
	}
	var next atomic.Int64
	parallel.Rows(workers, func(_, _ int) {
		for {
			lo := int(next.Add(int64(grain))) - grain
			if lo >= n {
				return
			}
			work(lo, min(lo+grain, n))
		}
	})
}

// vote counts indices in the sorted class space shared by every bootstrap tree.
func (m *RandomForestClassifier) vote(x [][]float64, out []int) {
	if m.trees.soft != nil {
		m.softRows(x, out)
		return
	}
	if m.trees.depth != 0 && len(x) >= 4 {
		m.trees.predictLevels(x, nil, out, m.classes)
		return
	}
	if m.quick {
		m.voteQuick(x, out)
		return
	}
	k, nodes, roots := len(m.classes), m.trees.nodes, m.trees.roots
	if useRowGroups && len(x) >= 32 && k <= 32 && len(roots) <= 65535 {
		m.voteRows(x, out)
		return
	}
	if k == 2 && len(roots) >= 32 {
		m.voteBinary(x, out)
		return
	}
	var small [walkBlock]int
	var leaf [walkBlock]float64
	if len(roots) >= min(len(x), 24) || k > walkBlock {
		votes := small[:]
		if k > len(small) {
			votes = make([]int, k)
		}
		votes = votes[:k]
		majority := len(roots)/2 + 1
		for i, row := range x {
			clear(votes)
			best := -1
			// A unanimous first group already holds the majority.
			for lo, hi := 0, min(majority, walkBlock); lo < len(roots) && best < 0; lo, hi = hi, min(hi+walkBlock, len(roots)) {
				nodes.leaves(roots[lo:hi], row, &leaf)
				for _, value := range leaf[:hi-lo] {
					class := int(value)
					votes[class]++
					if votes[class] == majority {
						best = class
					}
				}
			}
			if best < 0 {
				best = mostVotes(votes)
			}
			out[i] = m.classes[best]
		}
		return
	}
	size := min(len(x), walkBlock) * k
	votes := small[:]
	if size > len(votes) {
		votes = make([]int, size)
	}
	votes = votes[:size]
	for len(x) > 0 {
		rows := x[:min(len(x), walkBlock)]
		clear(votes)
		for _, root := range roots {
			nodes.leavesRows(root, rows, &leaf)
			for i, value := range leaf[:len(rows)] {
				votes[i*k+int(value)]++
			}
		}
		for i := range rows {
			out[i] = m.classes[mostVotes(votes[i*k:(i+1)*k])]
		}
		x, out = x[len(rows):], out[len(rows):]
	}
}

// voteRows bounds the histogram to 32 rows of at most 32 classes.
// At most 65535 trees vote, so a counter cannot overflow.
func (m *RandomForestClassifier) voteRows(x [][]float64, out []int) {
	f := m.trees
	k := len(m.classes)
	if k == 2 {
		// Count positive leaves in row batches. A tie selects class zero.
		var votes [walkBlock]float64
		for len(x) > 0 {
			n := min(walkBlock, len(x))
			clear(votes[:n])
			m.trees.sumRows(x[:n], votes[:n])
			for i, v := range votes[:n] {
				out[i] = m.trees.binaryLabel(m.classes, v)
			}
			x, out = x[n:], out[n:]
		}
		return
	}
	var leaf [walkBlock]float64
	var counts [32 * 32]uint16
	for len(x) > 0 {
		n := min(32, len(x))
		clear(counts[:n*k])
		for _, root := range f.roots {
			f.nodes.leavesRows(root, x[:n], &leaf)
			for i, v := range leaf[:n] {
				counts[i*k+int(v)]++
			}
		}
		for i := range n {
			out[i] = m.classes[mostVotes(counts[i*k:][:k])]
		}
		x, out = x[n:], out[n:]
	}
}

// A tie favors class zero, so it only needs half the votes in an
// even-sized forest. Check for an irreversible decision at block
// boundaries without changing the order of the trees.
func (m *RandomForestClassifier) voteBinary(x [][]float64, out []int) {
	var values [walkBlock]float64
	f := m.trees
	neg, pos := (len(f.roots)+1)/2, len(f.roots)/2+1
	for i, row := range x {
		ones, seen := 0, 0
		for {
			// Neither class can win before need more trees. A minimum
			// block amortizes the traversal setup on close votes.
			need := min(pos-ones, neg-(seen-ones))
			n := min(len(f.roots)-seen, walkBlock, max(24, need))
			f.nodes.leaves(f.roots[seen:seen+n], row, &values)
			for _, v := range values[:n] {
				ones += int(v)
			}
			seen += n
			if ones >= pos {
				out[i] = m.classes[1]
				break
			}
			if seen-ones >= neg {
				out[i] = m.classes[0]
				break
			}
		}
	}
}

// voteQuick visits one tree at a time and stops at the tree that completes a
// majority. It returns the number of splits it evaluated.
func (m *RandomForestClassifier) voteQuick(x [][]float64, out []int) (splits int) {
	nodes, roots := m.trees.nodes, m.trees.roots
	var small [32]int
	votes := small[:]
	if len(m.classes) > len(votes) {
		votes = make([]int, len(m.classes))
	}
	votes = votes[:len(m.classes)]
	majority := len(roots)/2 + 1
rows:
	for i, row := range x {
		clear(votes)
		for _, p := range roots {
			n := &nodes[p]
			for n.left != 0 {
				left := p + int(n.left)
				p = left + 1
				if row[n.feature] <= n.value {
					p = left
				}
				n = &nodes[p]
				splits++
			}
			class := int(n.value)
			votes[class]++
			if votes[class] == majority {
				out[i] = m.classes[class]
				continue rows
			}
		}
		out[i] = m.classes[mostVotes(votes)]
	}
	return splits
}

// settlesQuickly samples training rows. Overlapping the descents pays for its
// setup only if a vote needs more than about two splits per tree. Easily
// separated classes and stumps need fewer, because short paths agree early.
func (m *RandomForestClassifier) settlesQuickly(x [][]float64) bool {
	const samples = 32
	step := max(1, len(x)/samples)
	rows := make([][]float64, 0, samples)
	for i := 0; i < len(x) && len(rows) < samples; i += step {
		rows = append(rows, x[i])
	}
	return m.voteQuick(rows, make([]int, len(rows))) <= 2*len(m.trees.roots)*len(rows)
}

// mostVotes resolves ties in favor of the first (lowest) class.
func mostVotes[T int | uint16 | float64](votes []T) int {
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
	trees    *forest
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
	m.trees = m.cfg.fitTrees(x, nil, nil, y, 0, d)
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
	if len(m.trees.roots) >= 16 && m.nFeature <= 8*len(m.trees.roots) {
		if b := compactQueries(x); b != nil {
			x = b.rows
			defer expandPredictions(b, out)
		}
	}
	f := m.trees
	if serialForest(len(x), len(f.roots)) {
		f.average(x, out[:len(x)])
	} else {
		forestRows(len(x), f.depth != 0, func(lo, hi int) { f.average(x[lo:hi], out[lo:hi]) })
	}
	return out, nil
}

func (f *forest) average(x [][]float64, out []float64) {
	if f.depth != 0 && len(x) >= 4 {
		f.predictLevels(x, out, nil, nil)
		return
	}
	if f.acrossRows(len(x)) {
		f.sumRows(x, out)
	} else {
		for i, row := range x {
			out[i] = f.sum(row)
		}
	}
	for i := range out {
		out[i] /= float64(len(f.roots))
	}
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
