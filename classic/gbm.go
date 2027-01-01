package classic

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sort"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// --- gradient boosting (Friedman 2001) ------------------------------------
//
// Gradient boosting builds an additive model F(x) = F_0 + lr·Σ_m h_m(x) as a
// stagewise greedy approximation to the minimiser of a differentiable loss
// (Friedman, "Greedy Function Approximation: A Gradient Boosting Machine",
// Annals of Statistics 29(5), 2001). Each weak learner h_m is a shallow
// regression tree fit to the negative gradient (the "pseudo-residuals") of the
// loss at the current model. For squared-error regression the negative gradient
// is exactly the residual y − F; for binary logistic classification it is
// y − σ(F). This is the algorithm at the core of XGBoost and LightGBM.

// gbmConfig holds the boosting hyper-parameters shared by the regressor and the
// classifier. Fields are unexported; callers set them through GBMOption values.
type gbmConfig struct {
	newton         bool    // use per-leaf logistic curvature in the classifier
	nEstimators    int     // number of boosting rounds M (sklearn default 100)
	learningRate   float64 // shrinkage applied to each tree (sklearn default 0.1)
	maxDepth       int     // maximum depth of each regression tree (sklearn default 3)
	minSamplesLeaf int     // minimum samples required at a leaf (sklearn default 1)
	subsample      float64 // row-subsampling fraction per round (sklearn default 1.0)
	seed           int64   // RNG seed for subsampling (deterministic given seed)
	histBins       int     // >0 enables the histogram weak learner with this many bins (0 = exact)
}

func defaultGBMConfig() gbmConfig {
	return gbmConfig{
		nEstimators:    100,
		learningRate:   0.1,
		maxDepth:       3,
		minSamplesLeaf: 1,
		subsample:      1.0,
		seed:           0,
	}
}

// GBMOption configures a [GradientBoostingRegressor] or
// [GradientBoostingClassifier]. Construct options with the With* helpers and
// pass them to the New* constructors (functional-options pattern).
type GBMOption func(*gbmConfig)

// WithGBMNEstimators sets the number of boosting rounds M (the number of trees).
// Must be ≥ 0; 0 yields the initial constant model only. sklearn default: 100.
func WithGBMNEstimators(m int) GBMOption { return func(c *gbmConfig) { c.nEstimators = m } }

// WithGBMLearningRate sets the shrinkage factor applied to every tree's
// contribution. Must be ≥ 0; smaller values need more estimators but generalise
// better (the shrinkage/estimators trade-off). 0 disables all trees, leaving the
// initial constant model. sklearn default: 0.1.
func WithGBMLearningRate(lr float64) GBMOption { return func(c *gbmConfig) { c.learningRate = lr } }

// WithGBMMaxDepth sets the maximum depth of each weak-learner regression tree.
// Must be ≥ 1; depth controls the order of feature interactions each tree can
// capture. sklearn default: 3.
func WithGBMMaxDepth(d int) GBMOption { return func(c *gbmConfig) { c.maxDepth = d } }

// WithGBMMinSamplesLeaf sets the minimum number of training samples a leaf must
// contain. Must be ≥ 1. Larger values regularise the trees. sklearn default: 1.
func WithGBMMinSamplesLeaf(n int) GBMOption { return func(c *gbmConfig) { c.minSamplesLeaf = n } }

// WithGBMNewtonLeaves enables curvature-adjusted leaf values for binary
// classification. Splits still use the residuals. Each leaf divides the
// sum of its residuals by the summed logistic curvature, clipping the
// result to [-4,4] before applying the learning rate. This can reduce
// the number of boosting rounds needed to reach a target loss.
// The default uses mean residuals. Regressors ignore this option.
func WithGBMNewtonLeaves() GBMOption { return func(c *gbmConfig) { c.newton = true } }

// WithGBMHistogram switches the weak-learner grower to the histogram algorithm,
// binning each feature into nbins quantile bins and finding splits by scanning
// per-bin gradient histograms instead of the exact sorted-sample walk. This is
// the large-N fast path (measured 5.85× faster fit at 60k×20 with identical
// holdout accuracy); the split thresholds become data quantiles rather than
// exact midpoints, so the trees differ from the default exact grower but the
// boosted model matches within noise at nbins=256. nbins is clamped to ≥2; a
// typical value is 256. Passing nbins ≤ 0 leaves the exact grower in place.
func WithGBMHistogram(nbins int) GBMOption { return func(c *gbmConfig) { c.histBins = nbins } }

// WithGBMSubsample sets the fraction of training rows drawn without replacement to
// fit each tree (stochastic gradient boosting, Friedman 2002). Must be in
// (0, 1]; values < 1 add variance-reducing randomness and require a seed for
// reproducibility. sklearn default: 1.0 (no subsampling, fully deterministic).
func WithGBMSubsample(f float64) GBMOption { return func(c *gbmConfig) { c.subsample = f } }

// WithGBMSeed sets the RNG seed used for row subsampling when subsample < 1. The
// fit is deterministic for a given seed. Default: 0.
func WithGBMSeed(s int64) GBMOption { return func(c *gbmConfig) { c.seed = s } }

func (c *gbmConfig) validate(n int) error {
	if c.nEstimators < 0 {
		return fmt.Errorf("classic: nEstimators must be ≥ 0, got %d", c.nEstimators)
	}
	if c.learningRate < 0 {
		return fmt.Errorf("classic: learningRate must be ≥ 0, got %g", c.learningRate)
	}
	if c.maxDepth < 1 {
		return fmt.Errorf("classic: maxDepth must be ≥ 1, got %d", c.maxDepth)
	}
	if c.minSamplesLeaf < 1 {
		return fmt.Errorf("classic: minSamplesLeaf must be ≥ 1, got %d", c.minSamplesLeaf)
	}
	if c.subsample <= 0 || c.subsample > 1 {
		return fmt.Errorf("classic: subsample must be in (0,1], got %g", c.subsample)
	}
	if n == 0 {
		return fmt.Errorf("classic: empty training set")
	}
	return nil
}

// --- shallow CART regression tree (the weak learner) ----------------------

// gbmNode is one node of a gbmTree: either a leaf carrying a prediction value or
// an internal split on feature ≤ threshold.
type gbmNode struct {
	leaf        bool
	value       float64 // leaf prediction before learning-rate shrinkage
	feature     int     // split feature index (internal nodes)
	threshold   float64 // split threshold; row goes left iff x[feature] ≤ threshold
	left, right *gbmNode
}

// gbmTree is a shallow CART regression tree used as the boosting weak learner.
// It is grown greedily by maximising squared-error (variance) reduction at each
// split — equivalent to the split ranking of sklearn's "friedman_mse" criterion,
// since both are monotone in (n_l·n_r/n)·(mean_l − mean_r)². By default leaves
// predict the mean of the targets that reach them.
type gbmTree struct {
	root *gbmNode
}

// fitGBMTree grows a regression tree on the rows in idx predicting target y.
func fitGBMTree(x [][]float64, y []float64, idx []int, maxDepth, minLeaf int) *gbmTree {
	t := &gbmTree{}
	t.root = buildGBMNode(x, y, idx, 0, maxDepth, minLeaf)
	return t
}

func mean(y []float64, idx []int) float64 {
	var s float64
	//perfscan:ignore PS3010 small per-node gather-sum, bounded by node size
	for _, i := range idx {
		s += y[i]
	}
	return s / float64(len(idx))
}

func buildGBMNode(x [][]float64, y []float64, idx []int, depth, maxDepth, minLeaf int) *gbmNode {
	value := mean(y, idx)
	// Stop: depth budget exhausted, or too few samples to make two valid leaves.
	if depth >= maxDepth || len(idx) < 2*minLeaf {
		return &gbmNode{leaf: true, value: value}
	}
	feat, thr, ok := bestGBMSplit(x, y, idx, minLeaf)
	if !ok {
		return &gbmNode{leaf: true, value: value}
	}
	var left, right []int
	for _, i := range idx {
		if x[i][feat] <= thr {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	return &gbmNode{
		feature:   feat,
		threshold: thr,
		left:      buildGBMNode(x, y, left, depth+1, maxDepth, minLeaf),
		right:     buildGBMNode(x, y, right, depth+1, maxDepth, minLeaf),
	}
}

// bestGBMSplit finds the (feature, threshold) maximising variance reduction.
// It scans features in ascending order and thresholds at midpoints between
// adjacent distinct values, keeping the first strictly-improving split (matching
// sklearn's tie-breaking). Returns ok=false when no positive-gain split exists.
func bestGBMSplit(x [][]float64, y []float64, idx []int, minLeaf int) (feat int, thr float64, ok bool) {
	n := len(idx)
	var total float64
	//perfscan:ignore PS3010 reference oracle bestGBMSplit, test-only
	for _, i := range idx {
		total += y[i]
	}
	d := len(x[idx[0]])
	bestGain := 0.0
	sorted := make([]int, n)
	//perfscan:ignore PS3068 reference oracle copy, test-only
	for f := 0; f < d; f++ {
		copy(sorted, idx)
		ff := f
		// REFERENCE IMPLEMENTATION — deliberately left simple. gbmBuilder is the
		// production grower and is validated bit-identical against this one; optimizing
		// an oracle defeats its purpose. Reachable only from gbm_test.go.
		//perfscan:ignore PS3002,PS3005 reference implementation the production grower is checked against
		sort.Slice(sorted, func(a, b int) bool { return x[sorted[a]][ff] < x[sorted[b]][ff] })
		var leftSum float64
		for k := 0; k < n-1; k++ {
			leftSum += y[sorted[k]]
			nl, nr := k+1, n-(k+1)
			if nl < minLeaf || nr < minLeaf {
				continue
			}
			//perfscan:ignore PS3009,PS3057 reference oracle value read, test-only | reference oracle, test-only
			vk, vn := x[sorted[k]][f], x[sorted[k+1]][f]
			if vk == vn { // cannot split between equal values
				continue
			}
			meanL := leftSum / float64(nl)
			meanR := (total - leftSum) / float64(nr)
			diff := meanL - meanR
			gain := float64(nl) * float64(nr) / float64(n) * diff * diff
			if gain > bestGain {
				bestGain = gain
				feat, thr, ok = f, (vk+vn)/2, true
			}
		}
	}
	return feat, thr, ok
}

// gbmBuilder is the fast, allocation-light weak-learner grower used by the
// boosting Fit loops. It presorts every feature ONCE per Fit (the feature order
// depends only on X, never on the per-round residual target) and reuses that
// order across all M rounds, partitioning columns in place at each split — the
// same presort/partition scheme as the CART builder. It produces bit-identical
// trees to fitGBMTree (splits only fall between distinct adjacent values, so tie
// order is irrelevant), but replaces the per-node sort.Slice with an O(d·m) copy
// and O(d·m·depth) partition, and M presorts with one.
type gbmBuilder struct {
	newton   bool
	y        []float64 // current round's target (set per round before fit)
	n, d     int
	maxDepth int
	minLeaf  int
	master   [][]int   // presorted [0..n) by each feature (built once, immutable)
	work     [][]int   // writable columns for partitions and subsamples
	cols     [][]int   // current columns; cols[f][start:end] = node samples sorted by f
	part     []int     // stable-partition scratch (len n)
	goLeft   []uint8   // one for a sample in the left child
	inSet    []bool    // membership of a round's subsample (len n)
	xt       []float64 // x FEATURE-MAJOR: xt[f*n+i] = x[i][f] (len n*d, built once, immutable)
	distinct []bool    // every adjacent pair differs, even in a subset
	factors  []float64 // nLeft*nRight/n shared by all features of this node
	contrib  []float64 // leaf value for each sample of a full round
	full     bool
	results  []gbmSplit
	partW    [][]int // per-worker right-partition scratch for the parallel column partition (nw × n)
}

// gbmRadixCutoff is the row count above which the ONE-TIME presort of a feature switches from
// the comparison sort to the radix. It is deliberately NOT the CART builder's cutoff, which
// governs a PER-NODE sort of a shrinking range and wants a much lower value: sharing one
// constant made lowering it for CART regress GBMFit by about 25% and change GBM's trees, and
// splitting them makes both changes bit-identical in their own path.
//
//perfscan:ignore PS6023 one-time presort setup, resource-only
const gbmRadixCutoff = 512

// Two bands must each have enough samples across their features.
const gbmSplitParWork = 1 << 13

// newGBMBuilder argsorts every feature once and allocates the reusable scratch.
func newGBMBuilder(x [][]float64, n, d, maxDepth, minLeaf int) *gbmBuilder {
	b := &gbmBuilder{n: n, d: d, maxDepth: maxDepth, minLeaf: minLeaf}
	b.master = make([][]int, d)
	mbase := make([]int, n*d)
	b.distinct = make([]bool, d)
	b.xt = make([]float64, n*d)
	// Each band owns its radix scratch. Limit total scratch to 32 MiB
	// or one band for very large matrices.
	bands := min(runtime.GOMAXPROCS(0), d, max(1, n*d/(1<<15)), max(1, (32<<20)/24/n))
	parallel.Rows(bands, func(lo, hi int) {
		var rk, rtk []uint64
		var rti []int
		if n >= gbmRadixCutoff {
			rk, rtk, rti = make([]uint64, n), make([]uint64, n), make([]int, n)
		}
		for f := lo * d / bands; f < hi*d/bands; f++ {
			col := mbase[f*n : f*n+n : f*n+n]
			xf := b.xt[f*n : f*n+n : f*n+n]
			for i := range col {
				col[i] = i
				xf[i] = x[i][f]
			}
			if n >= gbmRadixCutoff {
				gbmRadixByKey(col, xf, rk, rtk, rti)
			} else {
				//perfscan:ignore PS3002,PS6009 trivial membership reset loop, not a sort | resource-only; trivial reset loop
				sort.Slice(col, func(a, c int) bool { return xf[col[a]] < xf[col[c]] })
			}
			b.distinct[f] = true
			for i := 1; i < n; i++ {
				if !(xf[col[i-1]] < xf[col[i]]) {
					b.distinct[f] = false
					break
				}
			}
			b.master[f] = col
		}
	})
	cbase := make([]int, n*d)
	b.cols = make([][]int, d)
	for f := 0; f < d; f++ {
		b.cols[f] = cbase[f*n : f*n+n : f*n+n]
	}
	b.work = b.cols
	b.goLeft = make([]uint8, n)
	b.inSet = make([]bool, n)
	b.factors = make([]float64, n)
	b.contrib = make([]float64, n)
	nw := min(d, runtime.GOMAXPROCS(0), max(1, d*n/(gbmSplitParWork/2)))
	b.results = make([]gbmSplit, nw)
	b.partW = make([][]int, nw)
	for c := range b.partW {
		b.partW[c] = make([]int, n)
	}
	b.part = b.partW[0]
	return b
}

// fit grows one weak-learner tree over the round's sample set idx using the
// current b.y target. It seeds the working columns from the presorted master
// (a read-only view for full rounds, else an order-preserving filter).
func (b *gbmBuilder) fit(idx []int) *gbmTree {
	m := len(idx)
	b.full = m == b.n
	if b.full {
		b.cols = b.master
	} else {
		b.cols = b.work
		for _, i := range idx {
			b.inSet[i] = true
		}
		for f := 0; f < b.d; f++ {
			mc := b.master[f]
			w := 0
			for _, s := range mc {
				if b.inSet[s] {
					b.cols[f][w] = s
					w++
				}
			}
		}
		for _, i := range idx {
			b.inSet[i] = false
		}
	}
	return &gbmTree{root: b.buildNode(0, m, 0)}
}

func (b *gbmBuilder) lastContrib() []float64 { return b.contrib }

func (b *gbmBuilder) buildNode(start, end, depth int) *gbmNode {
	ids := b.cols[0][start:end]
	var total float64
	for _, i := range ids {
		total += b.y[i]
	}
	if depth < b.maxDepth && len(ids) >= 2*b.minLeaf {
		split := b.bestSplit(start, end, total)
		if split.gain > 0 {
			mid := b.partition(start, end, split.feature, split.threshold, depth+1 == b.maxDepth)
			return &gbmNode{
				feature: split.feature, threshold: split.threshold,
				left:  b.buildNode(start, mid, depth+1),
				right: b.buildNode(mid, end, depth+1),
			}
		}
	}
	value := total / float64(len(ids))
	if b.newton {
		value = gbmNewtonLeaf(b.y, ids)
	}
	if b.full {
		for _, i := range ids {
			b.contrib[i] = value
		}
	}
	return &gbmNode{leaf: true, value: value}
}

type gbmSplit struct {
	feature         int
	threshold, gain float64
}

// The left/right size factor is identical across the feature scans.
// Preserve the original multiplication and division order.
func (b *gbmBuilder) bestSplit(start, end int, total float64) gbmSplit {
	n := end - start
	for left := b.minLeaf; left <= n-b.minLeaf; left++ {
		b.factors[left] = float64(left) * float64(n-left) / float64(n)
	}
	nw := min(len(b.results), b.d*n/(gbmSplitParWork/2))
	if nw <= 1 {
		return b.scanFeatures(0, b.d, start, end, total)
	}
	parallel.Rows(nw, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			b.results[c] = b.scanFeatures(c*b.d/nw, (c+1)*b.d/nw, start, end, total)
		}
	})
	best := b.results[0]
	for _, candidate := range b.results[1:nw] {
		if candidate.gain > best.gain {
			best = candidate
		}
	}
	return best
}

// Stable partition preserves sorted order. For a distinct feature there
// are no ties to check, so only the winning cut needs its feature values.
func (b *gbmBuilder) scanFeatures(f0, f1, start, end int, total float64) gbmSplit {
	n := end - start
	best := gbmSplit{}
	var limit float64
	slack := math.Abs(total) * float64(n) * 0x1p-42
	for f := f0; f < f1; f++ {
		ids := b.cols[f][start:end]
		values := b.xt[f*b.n : (f+1)*b.n]
		distinct := b.distinct[f]
		var leftSum float64
		cut := 0
		for left := 1; left <= n-b.minLeaf; left++ {
			leftSum += b.y[ids[left-1]]
			if left < b.minLeaf || (!distinct && values[ids[left-1]] == values[ids[left]]) {
				continue
			}
			// Use the same conservative bound as the histogram scan. Only
			// skip a candidate if rounding cannot make it a winner.
			gap := math.Abs(leftSum*float64(n)-total*float64(left)) + slack
			if gap*gap < limit*float64(left)*float64(n-left) {
				continue
			}
			diff := leftSum/float64(left) - (total-leftSum)/float64(n-left)
			gain := b.factors[left] * diff * diff
			if gain > best.gain {
				best.gain = gain
				limit = 0
				if n <= 1<<30 && gain >= 0x1p-900 && gain <= 0x1p900 {
					limit = gain * float64(n) * (1 - 0x1p-40)
				}
				cut = left
			}
		}
		if cut != 0 {
			best.feature = f
			best.threshold = (values[ids[cut-1]] + values[ids[cut]]) / 2
		}
	}
	return best
}

// Terminal children only need column zero for their ordered means.
// Internal nodes reuse the stable partition for every split candidate.
func (b *gbmBuilder) partition(start, end, feat int, thr float64, terminal bool) int {
	xf := b.xt[feat*b.n : (feat+1)*b.n]
	mid := start
	for _, id := range b.cols[feat][start:end] {
		var left uint8
		if xf[id] <= thr {
			left = 1
		}
		b.goLeft[id] = left
		mid += int(left)
	}
	// The first split writes directly from the immutable presort into
	// the work columns. Deeper splits partition those columns in place.
	src := b.cols
	b.cols = b.work
	if terminal || max(mid-start, end-mid) < 2*b.minLeaf {
		b.partitionFeatures(src, 0, 1, start, end, b.part)
		return mid
	}
	nw := min(len(b.partW), b.d*(end-start)/(gbmSplitParWork/2))
	if nw <= 1 {
		b.partitionFeatures(src, 0, b.d, start, end, b.part)
		return mid
	}
	parallel.Rows(nw, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			b.partitionFeatures(src, c*b.d/nw, (c+1)*b.d/nw, start, end, b.partW[c])
		}
	})
	return mid
}

func (b *gbmBuilder) partitionFeatures(src [][]int, f0, f1, start, end int, part []int) {
	for f := f0; f < f1; f++ {
		col := b.cols[f][start:end]
		left, right := 0, 0
		for _, id := range src[f][start:end] {
			// The unused store is overwritten before it can be read.
			col[left] = id
			part[right] = id
			side := int(b.goLeft[id])
			left += side
			right += 1 - side
		}
		copy(col[left:], part[:right])
	}
}

func (n *gbmNode) predict(row []float64) float64 {
	for !n.leaf {
		if row[n.feature] <= n.threshold {
			n = n.left
		} else {
			n = n.right
		}
	}
	return n.value
}

// Predict returns the tree's prediction for each row of x.
func (t *gbmTree) Predict(x [][]float64) []float64 {
	out := make([]float64, len(x))
	//perfscan:ignore PS3065 error-return path, cold
	for i, row := range x {
		out[i] = t.root.predict(row)
	}
	return out
}

// Full rounds already have the exact contribution of every sample.
// Subsampled rounds also need predictions for the out-of-bag rows.
func addTreeScore(f []float64, gb gbmGrower, tree *gbmTree, x [][]float64, csr *CSR, lr float64, fullSample bool) {
	if fullSample {
		c := gb.lastContrib()
		for i := range f {
			f[i] += lr * c[i]
		}
		return
	}
	if csr != nil {
		for i := range f {
			f[i] += lr * tree.root.predictCSR(csr.row(i))
		}
		return
	}
	for i := range f {
		f[i] += lr * tree.root.predict(x[i])
	}
}

func subsampleIdx(idx []int, subsample float64, rng *rand.Rand) []int {
	if subsample >= 1 {
		return idx
	}
	n := len(idx)
	for i := range idx {
		idx[i] = i
	}
	rng.Shuffle(n, func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
	k := int(math.Floor(subsample * float64(n)))
	if k < 1 {
		k = 1
	}
	return idx[:k]
}

func validX(x [][]float64, y int) (int, int, error) {
	n := len(x)
	if n == 0 || y != n {
		return 0, 0, fmt.Errorf("classic: bad shapes n=%d len(y)=%d", n, y)
	}
	d := len(x[0])
	for _, row := range x {
		if len(row) != d {
			return 0, 0, fmt.Errorf("classic: ragged X")
		}
	}
	return n, d, nil
}

// --- GradientBoostingRegressor --------------------------------------------

// GradientBoostingRegressor is a gradient-boosting machine for regression under
// squared-error loss (Friedman 2001). It fits an additive model
//
//	F(x) = F_0 + learningRate · Σ_m tree_m(x)
//
// where F_0 = mean(y) and each tree_m is a shallow CART regression tree fit to
// the residuals r = y − F_{m−1} (the negative gradient of ½(y−F)²). Because the
// residual IS the negative gradient for squared error, no per-leaf line search
// is needed and predictions track sklearn's GradientBoostingRegressor closely.
//
// # For AI practitioners
//
// Construct with [NewGradientBoostingRegressor] and functional options
// ([WithGBMNEstimators], [WithGBMLearningRate], [WithGBMMaxDepth], [WithGBMMinSamplesLeaf],
// [WithGBMSubsample], [WithGBMSeed]); defaults mirror sklearn (100 trees, lr 0.1,
// depth 3, subsample 1.0). Boosting is the dominant method for tabular data and
// routinely beats a single tree and any linear model on nonlinear targets. The
// per-round training MSE is monotonically non-increasing (each tree descends the
// gradient).
//
// # For everyone else
//
// This grows many tiny decision trees one after another, each one correcting the
// mistakes the previous trees left behind, and adds a small slice of each into a
// running total. Together the little trees add up to a flexible predictor that
// captures curves and interactions a straight-line fit cannot.
//
// Reference: Friedman, "Greedy Function Approximation: A Gradient Boosting
// Machine", Annals of Statistics 29(5):1189–1232, 2001.
type GradientBoostingRegressor struct {
	cfg       gbmConfig
	init      float64 // F_0 = mean(y)
	nFeat     int     // feature count seen in Fit, for the Predict width guard
	packed    []gbmShallow
	trees     []*gbmTree // staged weak learners
	trainLoss []float64  // per-round training MSE (length nEstimators+1)
	fitted    bool
}

// NewGradientBoostingRegressor builds a regressor with the given options applied
// over the sklearn-matching defaults (100 trees, learningRate 0.1, maxDepth 3,
// minSamplesLeaf 1, subsample 1.0, seed 0).
func NewGradientBoostingRegressor(opts ...GBMOption) *GradientBoostingRegressor {
	cfg := defaultGBMConfig()
	for _, o := range opts {
		o(&cfg)
	}
	cfg.newton = false
	return &GradientBoostingRegressor{cfg: cfg}
}

// Fit trains the additive model on X[n][d] with continuous targets y[n]. It
// returns an error on empty or ragged input or an out-of-range hyper-parameter.
func (m *GradientBoostingRegressor) Fit(x [][]float64, y []float64) error {
	n, d, err := validX(x, len(y))
	if err != nil {
		return err
	}
	return m.fitBoost(x, nil, n, d, y)
}

func (m *GradientBoostingRegressor) fitBoost(x [][]float64, csr *CSR, n, d int, y []float64) error {
	if d == 0 && m.cfg.nEstimators > 0 {
		return fmt.Errorf("classic: X has zero features")
	}
	if err := m.cfg.validate(n); err != nil {
		return err
	}
	m.nFeat = d
	// F_0 = mean(y); running predictions f start there.
	var s float64
	for _, v := range y {
		s += v
	}
	m.init = s / float64(n)
	f := make([]float64, n)
	for i := range f {
		f[i] = m.init
	}
	m.trees = m.trees[:0]
	m.trainLoss = m.trainLoss[:0]
	m.trainLoss = append(m.trainLoss, mseLoss(y, f))

	rng := rand.New(rand.NewSource(m.cfg.seed))
	resid := make([]float64, n)
	var indices []int
	var gb gbmGrower
	if m.cfg.nEstimators > 0 {
		indices = allIndices(n)
		gb = boostGrower(m.cfg, x, csr, n, d, false)
	}
	for round := 0; round < m.cfg.nEstimators; round++ {
		for i := 0; i < n; i++ {
			resid[i] = y[i] - f[i] // negative gradient of ½(y−f)²
		}
		idx := subsampleIdx(indices, m.cfg.subsample, rng)
		tree := gb.grow(resid, idx)
		addTreeScore(f, gb, tree, x, csr, m.cfg.learningRate, len(idx) == n)
		m.trees = append(m.trees, tree)
		m.trainLoss = append(m.trainLoss, mseLoss(y, f))
	}
	m.packed = packGBM(m.trees, m.cfg.maxDepth, d)
	if m.packed != nil {
		m.trees = nil
	}
	m.fitted = true
	return nil
}

// gbmWidthCheck rejects a prediction row whose width differs from the feature
// count seen in Fit, matching every other estimator in this package. Without it a
// short row panics with a raw index-out-of-range inside the tree walk.
func gbmWidthCheck(x [][]float64, nFeat int, who string) error {
	for i, row := range x {
		if len(row) != nFeat {
			return fmt.Errorf("classic: %s row %d width %d, want %d", who, i, len(row), nFeat)
		}
	}
	return nil
}

// gbmPredictSum computes out[i] = init + lr·Σ_t tree_t(x[i]) for every row, chunk-parallel
// across GOMAXPROCS. Each row is independent (writes only out[i]) and its trees are summed in
// the same ascending order as the serial loop, so the result is BIT-IDENTICAL. Serial below a
// small work threshold.
func gbmPredictSum(init, lr float64, trees []*gbmTree, packed []gbmShallow, x [][]float64) []float64 {
	out := make([]float64, len(x))
	if count := len(trees) + len(packed); count >= 24 && len(x) >= 128 && len(x[0]) <= 4*count {
		if b := compactQueries(x); b != nil {
			x = b.rows
			defer expandPredictions(b, out)
		}
	}
	work := func(lo, hi int) { gbmScoreRows(init, lr, trees, packed, x[lo:hi], out[lo:hi]) }

	if runtime.GOMAXPROCS(0) <= 1 || len(x)*(len(trees)+len(packed)) < 1<<13 {
		work(0, len(x))
	} else {
		parallel.Rows(len(x), work)
	}
	return out
}

func gbmScoreRows(init, lr float64, trees []*gbmTree, packed []gbmShallow, x [][]float64, out []float64) {
	lo, hi := 0, len(x)

	if packed != nil {
		lo += gbmScorePrefix(out[lo:hi], x[lo:hi], packed, init, lr)
		for ; lo+4 <= hi; lo += 4 {
			a, b, c, d := x[lo], x[lo+1], x[lo+2], x[lo+3]
			s0, s1, s2, s3 := init, init, init, init
			for j := range packed {
				t := &packed[j]
				s0 += lr * t.predict(a)
				s1 += lr * t.predict(b)
				s2 += lr * t.predict(c)
				s3 += lr * t.predict(d)
			}
			out[lo], out[lo+1], out[lo+2], out[lo+3] = s0, s1, s2, s3
		}
		for i := lo; i < hi; i++ {
			row := x[i]
			s := init
			for j := range packed {
				s += lr * packed[j].predict(row)
			}
			out[i] = s
		}
		return
	}
	for i := lo; i < hi; i++ {
		s := init
		for _, tree := range trees {
			s += lr * tree.root.predict(x[i])
		}
		out[i] = s
	}
}

// Predict returns the boosted model's prediction F(x) = F_0 + lr·Σ_m h_m(x) for
// each row of x (the additive stagewise model of [GradientBoostingRegressor.Fit]).
// It errors if a row's width differs from the feature count seen at Fit.
func (m *GradientBoostingRegressor) Predict(x [][]float64) ([]float64, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: GradientBoostingRegressor.Predict before Fit")
	}
	if err := gbmWidthCheck(x, m.nFeat, "GradientBoostingRegressor.Predict"); err != nil {
		return nil, err
	}
	return gbmPredictSum(m.init, m.cfg.learningRate, m.trees, m.packed, x), nil
}

func mseLoss(y, f []float64) float64 {
	var s float64
	for i := range y {
		d := y[i] - f[i]
		s += d * d
	}
	return s / float64(len(y))
}

// --- GradientBoostingClassifier (binary) ----------------------------------

// GradientBoostingClassifier is a gradient-boosting machine for binary
// classification under logistic (binomial deviance) loss (Friedman 2001). It
// fits an additive log-odds model
//
//	F(x) = F_0 + learningRate · Σ_m tree_m(x),  P(y=1|x) = σ(F(x))
//
// where F_0 = log(p/(1−p)) is the log-odds of the base rate p = mean(y) and each
// tree_m is a shallow CART regression tree fit to the pseudo-residuals
// r = y − σ(F_{m−1}) (the negative gradient of the log loss). Predict thresholds
// σ(F) at 0.5.
//
// Multiclass boosting is out of scope; this classifier handles two classes
// labelled 0 and 1 only.
//
// # For AI practitioners
//
// Same options and sklearn-matching defaults as [GradientBoostingRegressor].
// By default each leaf predicts its mean log-loss residual. The optional
// [WithGBMNewtonLeaves] update uses local curvature to adjust the step.
// Tree structure, probabilities and the training loss curve can change.
//
// # For everyone else
//
// Like the regressor, it stacks many small trees, but here each tree nudges a
// running "score" up or down; squashing that score through an S-curve gives the
// probability that an example belongs to class 1, and 0.5 is the decision line.
//
// Reference: Friedman, "Greedy Function Approximation: A Gradient Boosting
// Machine", Annals of Statistics 29(5):1189–1232, 2001.
type GradientBoostingClassifier struct {
	cfg       gbmConfig
	init      float64 // F_0 = log-odds of the base rate
	nFeat     int     // feature count seen in Fit, for the predict width guard
	packed    []gbmShallow
	trees     []*gbmTree
	trainLoss []float64 // per-round training log loss (length nEstimators+1)
	fitted    bool
}

// NewGradientBoostingClassifier builds a binary classifier with the given
// options applied over the sklearn-matching defaults (100 trees,
// learningRate 0.1, maxDepth 3, minSamplesLeaf 1, subsample 1.0, seed 0).
func NewGradientBoostingClassifier(opts ...GBMOption) *GradientBoostingClassifier {
	cfg := defaultGBMConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &GradientBoostingClassifier{cfg: cfg}
}

// Fit trains the additive log-odds model on X[n][d] with binary labels y[n],
// each 0 or 1. It errors on empty/ragged input, a bad label, a degenerate
// single-class target (log-odds undefined), or an out-of-range hyper-parameter.
func (m *GradientBoostingClassifier) Fit(x [][]float64, y []int) error {
	n, d, err := validX(x, len(y))
	if err != nil {
		return err
	}
	return m.fitBoost(x, nil, n, d, y)
}

func (m *GradientBoostingClassifier) fitBoost(x [][]float64, csr *CSR, n, d int, y []int) error {
	if d == 0 && m.cfg.nEstimators > 0 {
		return fmt.Errorf("classic: X has zero features")
	}
	if err := m.cfg.validate(n); err != nil {
		return err
	}
	yf := make([]float64, n)
	var pos float64
	for i, v := range y {
		switch v {
		case 0:
			yf[i] = 0
		case 1:
			yf[i] = 1
			pos++
		default:
			return fmt.Errorf("classic: binary classifier needs labels 0/1, got %d", v)
		}
	}
	p := pos / float64(n)
	if p <= 0 || p >= 1 {
		return fmt.Errorf("classic: classifier needs both classes present (base rate %g)", p)
	}
	m.nFeat = d
	m.init = math.Log(p / (1 - p))
	f := make([]float64, n)
	for i := range f {
		f[i] = m.init
	}
	m.trees = m.trees[:0]
	m.trainLoss = m.trainLoss[:0]
	rng := rand.New(rand.NewSource(m.cfg.seed))
	resid := make([]float64, n)
	var indices []int
	var gb gbmGrower
	if m.cfg.nEstimators > 0 {
		indices = allIndices(n)
		gb = boostGrower(m.cfg, x, csr, n, d, true)
	}
	// The loss for the current scores and the next tree use separate
	// inputs. Finish both before updating f. This preserves the order
	// of the scalar loss reduction and every entry of the loss curve.
	var tree *gbmTree
	var loss float64
	var idx []int
	growAndMeasure := func(lo, hi int) {
		if lo == 0 {
			tree = gb.grow(resid, idx)
		}
		if hi == 2 {
			loss = logLoss(yf, f)
		}
	}
	concurrent := n >= 2048 && runtime.GOMAXPROCS(0) > 1 && parallel.Workers() > 1
	for round := 0; round < m.cfg.nEstimators; round++ {
		// negative gradient of log loss: resid = y − σ(f). Vectorize σ over the whole
		// score vector (recomputed every boosting round — ~18% of GBM fit); σ writes
		// into resid, then the subtraction runs in place. ~1 ulp, well inside the GBM
		// goldens' 1e-2 R² tolerance.
		simd.SigmoidF64(resid, f)
		for i := 0; i < n; i++ {
			resid[i] = yf[i] - resid[i]
		}
		idx = subsampleIdx(indices, m.cfg.subsample, rng)
		if concurrent {
			parallel.Rows(2, growAndMeasure)
		} else {
			growAndMeasure(0, 2)
		}
		m.trainLoss = append(m.trainLoss, loss)
		addTreeScore(f, gb, tree, x, csr, m.cfg.learningRate, len(idx) == n)
		m.trees = append(m.trees, tree)
	}
	m.trainLoss = append(m.trainLoss, logLoss(yf, f))
	m.packed = packGBM(m.trees, m.cfg.maxDepth, d)
	if m.packed != nil {
		m.trees = nil
	}
	m.fitted = true
	return nil
}

// decision returns the raw log-odds F(x) for each row.
func (m *GradientBoostingClassifier) decision(x [][]float64) []float64 {
	return gbmPredictSum(m.init, m.cfg.learningRate, m.trees, m.packed, x)
}

// PredictProba returns P(y=1|x) = σ(F(x)) for each row. It errors before Fit.
func (m *GradientBoostingClassifier) PredictProba(x [][]float64) ([]float64, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: GradientBoostingClassifier.PredictProba before Fit")
	}
	if err := gbmWidthCheck(x, m.nFeat, "GradientBoostingClassifier.PredictProba"); err != nil {
		return nil, err
	}
	f := m.decision(x)
	for i, v := range f {
		f[i] = sigmoid(v)
	}
	return f, nil
}

// Predict returns the hard 0/1 label for each row (σ(F) ≥ 0.5 ⇒ 1). It errors
// before Fit.
func (m *GradientBoostingClassifier) Predict(x [][]float64) ([]int, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: GradientBoostingClassifier.Predict before Fit")
	}
	if err := gbmWidthCheck(x, m.nFeat, "GradientBoostingClassifier.Predict"); err != nil {
		return nil, err
	}
	f := m.decision(x)
	return boostLabels(f), nil
}

func boostLabels(f []float64) []int {
	out := make([]int, len(f))
	for i, v := range f {
		if v >= 0 { // σ(v) ≥ 0.5 ⇔ v ≥ 0
			out[i] = 1
		}
	}
	return out
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	z := math.Exp(x)
	return z / (1 + z)
}

func logLoss(y, f []float64) float64 {
	// Mean binary cross-entropy. −(y·log σ(f) + (1−y)·log(1−σ(f))) = softplus((1−2y)·f)
	// exactly (y∈{0,1}), so one vectorized softplus per sample replaces the sigmoid +
	// two logs the old form recomputed every boosting round (~15% of GBM fit as scalar
	// math.Log). No eps clamp needed — softplus is stable at both tails. This is the
	// monitoring loss curve (predictions come from the trees), so the ~1-ulp SIMD shift
	// is invisible to the sklearn parity and keeps the curve monotonic.
	return simd.SoftplusNegLLSumF64(f, y) / float64(len(y))
}

// gbmRadixByKey sorts col ascending by key[col[·]] with an 8-pass LSD radix over the
// ORDER-PRESERVING bit image of the float64 — negatives become ^bits, non-negatives
// bits|signbit — which is monotonic in the float value, so an unsigned radix orders it.
// The same transform the CART builder's radixByFeature uses; GBM's presort never got it.
//
// O(n) per pass against pdqsort's O(n log n) comparisons, and the comparisons it
// replaces were the expensive kind: an indirection through col into a key column. Scratch
// is caller-owned so the d presorts share one allocation.
//
// Ties: equal keys keep their relative input order within a pass, and the input is the
// identity permutation, so equal values come out in ascending id order — at least as
// well-defined as the unstable comparison sort it replaces. Split thresholds sit between
// DISTINCT adjacent values, so tie order does not move any split either way.
func gbmRadixByKey(col []int, key []float64, k, tmpK []uint64, tmpI []int) {
	n := len(col)
	k = k[:n]
	for i, id := range col {
		u := math.Float64bits(key[id])
		if u&(1<<63) != 0 {
			u = ^u
		} else {
			u |= 1 << 63
		}
		k[i] = u
	}
	src, dst := col, tmpI[:n]
	srcK, dstK := k, tmpK[:n]
	var count [256]int
	//perfscan:ignore PS3078 stale line past EOF; radix presort already optimized
	for shift := uint(0); shift < 64; shift += 8 {
		count = [256]int{}
		for _, u := range srcK {
			count[(u>>shift)&0xff]++
		}
		sum := 0
		for i := range count {
			c := count[i]
			count[i] = sum
			sum += c
		}
		for i, u := range srcK {
			bkt := (u >> shift) & 0xff
			p := count[bkt]
			count[bkt]++
			dst[p] = src[i]
			dstK[p] = u
		}
		src, dst = dst, src
		srcK, dstK = dstK, srcK
	}
	// 8 (even) passes ⇒ src is the caller's col again, holding the sorted ids.
}

// For a binary label and r=y-p, |r|(1-|r|) equals p(1-p). This
// recovers the logistic curvature without another sigmoid or buffer.
func gbmNewtonLeaf(resid []float64, idx []int) float64 {
	var sum, curvature float64
	for _, i := range idx {
		r := resid[i]
		sum += r
		z := math.Abs(r)
		curvature += z * (1 - z)
	}
	if sum == 0 {
		return 0
	}
	// Bound steps for saturated probabilities, including zero curvature.
	if math.Abs(sum) >= 4*curvature {
		return math.Copysign(4, sum)
	}
	return sum / curvature
}
