package classic

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sort"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// Criterion selects the impurity measure a decision tree greedily minimises at
// each split (Breiman et al., "Classification and Regression Trees", 1984, §C18).
//
//   - [Gini] and [Entropy] are for classification. Gini impurity is
//     1−Σₖ pₖ² and entropy is −Σₖ pₖ·ln pₖ over the class proportions pₖ; both are
//     minimised at a pure node. Gini is scikit-learn's default because it avoids
//     the logarithm; the two rarely disagree on the chosen split.
//   - [MSE] (mean-squared-error / variance) is for regression: the node impurity
//     is the variance of the targets, so a split is scored by how much it reduces
//     within-child variance.
type Criterion int

const (
	// Gini is the default classification criterion: impurity 1−Σₖ pₖ².
	Gini Criterion = iota
	// Entropy is the alternative classification criterion: impurity −Σₖ pₖ·ln pₖ.
	Entropy
	// MSE is the regression criterion: node impurity is the target variance.
	MSE
)

// featureThreshold mirrors scikit-learn's FEATURE_THRESHOLD: two consecutive
// sorted feature values closer than this are treated as equal, so no split
// candidate is placed between them (avoids splitting on float noise).
const featureThreshold = 1e-7

// TreeOption configures a [DecisionTreeClassifier] or [DecisionTreeRegressor].
// Options follow the functional-options idiom (§C12); pass any combination to
// the constructor.
type TreeOption func(*cartConfig)

// cartConfig holds the shared hyper-parameters of a CART tree.
type cartConfig struct {
	maxDepth        int       // maximum depth; <0 means unlimited (default)
	minSamplesSplit int       // minimum samples required to split an internal node
	minSamplesLeaf  int       // minimum samples required at each leaf
	criterion       Criterion // impurity measure
	maxFeatures     int       // features considered per split; <=0 means all
}

func defaultTreeConfig(regression bool) cartConfig {
	c := cartConfig{maxDepth: -1, minSamplesSplit: 2, minSamplesLeaf: 1, maxFeatures: 0}
	if regression {
		c.criterion = MSE
	} else {
		c.criterion = Gini
	}
	return c
}

// WithMaxDepth caps the tree depth. The root is depth 0, so d=0 yields a single
// leaf (a stump predicting the global majority/mean) and d<0 (the default)
// leaves depth unlimited — an unlimited tree grows until every leaf is pure
// (§C21). Matches scikit-learn's max_depth (None ⇒ unlimited).
func WithMaxDepth(d int) TreeOption { return func(c *cartConfig) { c.maxDepth = d } }

// WithMinSamplesSplit sets the minimum number of samples an internal node must
// hold to be eligible for splitting (scikit-learn default 2). Values <2 are
// clamped to 2.
func WithMinSamplesSplit(n int) TreeOption {
	return func(c *cartConfig) {
		if n < 2 {
			n = 2
		}
		c.minSamplesSplit = n
	}
}

// WithMinSamplesLeaf sets the minimum number of samples required at each leaf; a
// split is rejected unless both children meet it (scikit-learn default 1).
// Larger values regularise the tree. Values <1 are clamped to 1.
func WithMinSamplesLeaf(n int) TreeOption {
	return func(c *cartConfig) {
		if n < 1 {
			n = 1
		}
		c.minSamplesLeaf = n
	}
}

// WithCriterion selects the impurity measure. For classifiers use [Gini]
// (default) or [Entropy]; regressors always use [MSE] and ignore this option.
func WithCriterion(cr Criterion) TreeOption { return func(c *cartConfig) { c.criterion = cr } }

// cartNode is one node of a fitted tree. Internal nodes carry a (feature,
// threshold) test; leaves carry a prediction.
type cartNode struct {
	leaf      bool
	feature   int     // split feature index (internal nodes)
	threshold float64 // samples with X[feature] <= threshold go left
	left      *cartNode
	right     *cartNode
	predClass int     // majority class index (classifier leaves)
	value     float64 // mean target (regressor leaves)
}

// splitFinder is a seeded random source used only when maxFeatures>0. Kept as a
// tiny LCG so the tree has no external dependency and stays deterministic.
type lcg struct{ state uint64 }

func (r *lcg) next() uint64 {
	// xorshift64* — small, fast, good enough for feature subsampling.
	r.state ^= r.state >> 12
	r.state ^= r.state << 25
	r.state ^= r.state >> 27
	return r.state * 2685821657736338717
}

func (r *lcg) intn(n int) int { return int(r.next() % uint64(n)) }

// nonzero returns s, or a fixed nonzero constant if s is 0 (xorshift requires a
// nonzero state).
func nonzero(s uint64) uint64 {
	if s == 0 {
		return 0x9e3779b97f4a7c15
	}
	return s
}

// cartBuilder carries the immutable inputs while a tree is being grown.
//
// Split finding uses a presort/partition scheme (the classic CART speed-up,
// sklearn's old PresortBestSplitter). Each feature is argsorted ONCE at fit time
// into cols[f]; a node owns the contiguous range cols[f][start:end] and, on
// splitting, each column is stably partitioned in place into left|right so both
// children inherit already-sorted ranges. This turns the per-node cost from
// O(d·n log n) (re-sorting every feature at every node) into O(d·n), and removes
// the sort.Slice closure/reflection overhead — while producing bit-identical
// splits, because thresholds only ever fall between DISTINCT adjacent values, so
// the ordering of tied values never affects a split decision.
type cartBuilder struct {
	soft       *leafVotes
	regBits    *regressionBits
	binary     *cartBits
	ranks      *forestRanks
	sample     []int
	x          [][]float64
	yi         []int     // class indices (classification)
	yf         []float64 // targets (regression)
	nClasses   int
	regression bool
	cfg        cartConfig
	rng        *lcg

	// presort/partition scratch, allocated once per fit and reused everywhere.
	cols    [][]int   // cols[f][start:end] = current node's samples, sorted asc by feature f
	part    []int     // scratch for the stable partition (len n)
	goLeft  []uint8   // 1 for a sample in the left child, 0 for the right child
	totCnt  []int     // reused class-count buffer (len nClasses); classification only
	leftCnt []int     // reused running left-count buffer (len nClasses); classification only
	delta   []float64 // delta[c] = clogc[c+1] - clogc[c]
	clogc   []float64 // Entropy only: clogc[c] = c·ln c cache (counts are integers), so a
	// node's weighted entropy is clogc[n] − Σ clogc[countₖ] with no per-split math.Log.
	codes [][]uint16 // optional exact tie codes by feature and sample
	// Per-worker counts and stable partition space.
	leftCntW [][]int
	partW    [][]int
	allFeats []int      // reused ascending [0..d) for the all-features split path
	featPool []int      // reused pool for feature subsampling (maxFeatures>0)
	featSub  []int      // reused subsample result (maxFeatures>0)
	sortBuf  []int      // reused per-feature sort scratch for the subsampled path
	nodeSlab []cartNode // current node chunk; see newNode
	// radix-sort scratch (reused): keys = order-preserving u64 of the feature value,
	// tmpI/tmpK = ping-pong buffers for the 8-pass LSD radix (replaces the sort.Slice
	// closure sort — the split-search's dominant cost).
	radixKeys []uint64
	radixTmpI []int
	radixTmpK []uint64
	// keyByID[id] = the current feature's value for sample id, filled once before a
	// sub-cutoff comparison sort so its comparator reads one contiguous float instead
	// of chasing b.x[id] (a scattered [][]float64 row pointer) on every comparison.
	keyByID []float64
	scratch *cartScratch // pooled backing for the buffers above; nil on the presort path
}

// cartScratch is the subsampled builder's working memory, recycled ACROSS trees. Recycling it
// is exactly as safe as the reuse the builder already does across the nodes of one tree: every
// buffer here is fully written before it is read at each node — keyByID and radixKeys are
// filled from the node's order, leftCnt is zeroed at the top
// of each sweep, totCnt is recomputed per node — which is what already lets one tree share them
// between thousands of nodes. Nothing distinguishes the first node of a new tree from the
// hundredth node of the old one.
//
// A random forest built 7 of these per tree and threw them away: initIdx was 32% of the fit's
// allocated bytes.
type cartScratch struct {
	sparseEntries     []cartEntry
	regSingle         []cartEntry // at most 4096 columns, read only after an active mark
	nodes             forestTree
	sortBuf           []int
	radixKeys         []uint64
	radixTmpI         []int
	radixTmpK         []uint64
	keyByID           []float64
	featPool, featSub []int
	idxBuf            []int
	totCnt            []int
	leftCnt           []int
	// clogc[c] = c·ln c, and its entries do NOT depend on n — a table built for a bigger
	// tree stays exactly right for a smaller one, so it is only ever extended.
	clogc, delta []float64
}

var cartScratchPool sync.Pool

// grownTo returns s resliced to n, allocating only when its capacity cannot hold n. The
// returned prefix is NOT cleared: every caller here fills before it reads.
func grownTo[T any](s []T, n int) []T {
	if cap(s) >= n {
		return s[:n]
	}
	return make([]T, n)
}

// release returns scratch after the forest has copied its final nodes.
func (b *cartBuilder) release() {
	if b.scratch != nil {
		cartScratchPool.Put(b.scratch)
		b.scratch = nil
	}
}

// subsampled reports whether per-split feature subsampling is active (the random
// forest case). When it is, only maxFeatures≈√d of the d columns are examined at
// each node, so the presort/partition scheme — which must keep ALL d columns
// validly partitioned at every node — costs more than it saves. The builder
// therefore falls back to the per-node sort-of-the-sampled-features path
// (buildIdx/bestSplitIdx) for forests, and uses presort/partition only when all
// features are considered (single trees, and every GBM weak learner).
func (b *cartBuilder) subsampled(d int) bool {
	return b.cfg.maxFeatures > 0 && b.cfg.maxFeatures < d
}

// initIdx allocates the reusable scratch the per-node (subsampled) split finder
// needs: the class-count buffers and a single sort buffer reused across features.
func (b *cartBuilder) initIdx(n int) {
	sc, _ := cartScratchPool.Get().(*cartScratch)
	if sc == nil {
		sc = &cartScratch{}
	}
	b.scratch = sc
	if !b.regression {
		sc.totCnt = grownTo(sc.totCnt, b.nClasses)
		sc.leftCnt = grownTo(sc.leftCnt, b.nClasses)
		b.totCnt, b.leftCnt = sc.totCnt, sc.leftCnt
	}
	sc.radixTmpI = grownTo(sc.radixTmpI, n)
	if b.binary != nil && b.binary.columns != nil {
		sc.sortBuf = grownTo(sc.sortBuf, n)
		clear(sc.sortBuf)
	}
	if b.binary == nil {
		sc.sortBuf = grownTo(sc.sortBuf, n)
		if b.regBits == nil {
			sc.radixKeys = grownTo(sc.radixKeys, n)
			if b.ranks == nil {
				sc.radixTmpK = grownTo(sc.radixTmpK, n)
			}
		}
		sc.keyByID = grownTo(sc.keyByID, n)
	}
	sc.featPool = grownTo(sc.featPool, len(b.x[0]))
	sc.featSub = grownTo(sc.featSub, b.cfg.maxFeatures)
	b.featPool, b.featSub = sc.featPool, sc.featSub
	b.sortBuf, b.radixKeys, b.radixTmpI = sc.sortBuf, sc.radixKeys, sc.radixTmpI
	b.radixTmpK, b.keyByID = sc.radixTmpK, sc.keyByID
	b.buildCLogC(n)
}

// allIdx returns the ascending [0..n) the subsampled build starts from, out of the pooled
// scratch. buildIdx partitions it in place and the finished tree does not reference it.
func (b *cartBuilder) allIdx(n int) []int {
	b.scratch.idxBuf = grownTo(b.scratch.idxBuf, n)
	idx := b.scratch.idxBuf
	for i := range idx {
		idx[i] = i
	}
	return idx
}

// buildCLogC caches clogc[c] = c·ln c for c∈[0,n] when the Entropy criterion is active
// (counts are integers ≤ n), so the impurity kernels evaluate no math.Log per candidate
// split — the log was ~52% of an entropy tree fit. No-op for Gini/regression.
func (b *cartBuilder) buildCLogC(n int) {
	if b.regression || b.cfg.criterion != Entropy {
		return
	}
	// Forest workers can reuse both tables across bootstrap samples.
	sc := b.scratch
	if sc == nil {
		sc = &cartScratch{}
	}
	if from := len(sc.delta); from < n {
		sc.clogc = append(sc.clogc, make([]float64, n+1-len(sc.clogc))...)
		sc.delta = append(sc.delta, make([]float64, n-from)...)
		for c := from + 1; c <= n; c++ {
			sc.clogc[c] = float64(c) * math.Log(float64(c))
			sc.delta[c-1] = sc.clogc[c] - sc.clogc[c-1]
		}
	}
	b.clogc, b.delta = sc.clogc[:n+1], sc.delta[:n]
}

// initColumns argsorts every feature once and allocates the reusable scratch the
// presort/partition split finder needs. Called once per Fit before build.
// treeRadixCutoff is the index count above which sorting `order` ascending by a
// feature value switches from the comparison sort to the 8-pass LSD radix. Below it
// the O(n log n) comparison sort's lower constant wins.
//
//perfscan:ignore PS6023 initColumns buffer alloc; cold one-time fit setup
const treeRadixCutoff = 32

// radixByFeature sorts order ascending by b.x[order[i]][ff]. Tie order is unspecified.
//
// THE OLD CLAIM THAT TIE ORDER CANNOT MATTER IS TOO STRONG, and it is worth correcting before
// someone leans on it. It rested on thresholds sitting between DISTINCT values — but the sweep
// skips a candidate cut when vals[p]-vals[p-1] <= featureThreshold, a TOLERANCE of 1e-7, so
// values that are distinct yet closer than that behave like ties: reordering them changes
// which pairs are adjacent and therefore which cuts are considered at all. Two sorts that
// disagree on such a run can grow different trees. It does not bite here — the CART digests
// are unchanged after moving the cutoff from 512 to 32 — but swapping either sort for a
// cheaper one has to be gated on a digest rather than argued from this comment. Closure-free O(n) radix on the order-preserving u64 transform
// of the float64 bits (negatives → ^bits, non-negatives → bits|sign): monotonic in
// the float value, so a plain unsigned radix orders it. Uses the reused scratch.
func (b *cartBuilder) radixByFeature(order []int, ff int) {
	n := len(order)
	if n < treeRadixCutoff {
		// Hoist the scattered b.x[id][ff] loads out of the O(n log n) comparator: fill a
		// contiguous id-indexed key once (O(n)), then compare those. Tie order stays
		// unspecified (irrelevant — thresholds sit between distinct values), so the
		// chosen split is unchanged.
		kb := b.keyByID
		for _, id := range order {
			//perfscan:ignore PS6024 partition write; resource/invariant class, no wallclock
			kb[id] = b.x[id][ff]
		}
		// slices.SortFunc, not sort.Slice: the latter reaches the elements through reflection,
		// so every call allocates a reflectlite.Swapper AND boxes the slice into an interface.
		// This one line was 68% of a forest fit's allocations. The comparator is by VALUE here
		// (order holds ids) rather than by index, and orders the same keys the same way; ties
		// still resolve unspecified, which the split choice does not depend on.
		//perfscan:ignore PS3002 copy compaction; already optimal memmove
		slices.SortFunc(order, func(a, c int) int {
			switch {
			case kb[a] < kb[c]:
				return -1
			case kb[a] > kb[c]:
				return 1
			}
			return 0
		})
		return
	}
	if b.ranks != nil {
		b.sortRanks(order, ff)
		return
	}
	k := b.radixKeys[:n]
	for i, id := range order {
		u := math.Float64bits(b.x[id][ff])
		if u&(1<<63) != 0 {
			u = ^u
		} else {
			u |= 1 << 63
		}
		k[i] = u
	}
	src, dst := order, b.radixTmpI[:n]
	srcK, dstK := k, b.radixTmpK[:n]
	// ALL EIGHT HISTOGRAMS IN ONE TRAVERSAL, so a pass whose byte is CONSTANT can be skipped.
	// A counting pass in which every key lands in the same bucket is the identity permutation —
	// a stable sort emits them in the order it read them — so skipping it changes nothing, and
	// the sorted order is the same permutation the eight-pass form produced.
	//
	// It pays because these keys are float64 bit patterns of one feature column: the sign and
	// exponent bytes barely move within a node, and deeper in the tree the high mantissa bytes
	// stop moving too. The single traversal is also cheaper than eight separate counting reads
	// of the same memory.
	var hist [8][256]int
	for _, u := range srcK {
		hist[0][u&0xff]++
		hist[1][(u>>8)&0xff]++
		hist[2][(u>>16)&0xff]++
		hist[3][(u>>24)&0xff]++
		hist[4][(u>>32)&0xff]++
		hist[5][(u>>40)&0xff]++
		hist[6][(u>>48)&0xff]++
		hist[7][(u>>56)&0xff]++
	}
	passes := 0
	//perfscan:ignore PS3044 already-fused single-scan histogram (classifyCounts); optimal
	for p := range 8 {
		shift := uint(p * 8)
		count := &hist[p]
		if count[(srcK[0]>>shift)&0xff] == n {
			continue // every key in one bucket: this pass is the identity
		}
		sum := 0
		// Form four exclusive offsets before advancing the running
		// bucket position. Counts sum to n, so integer grouping is exact.
		for i := 0; i < 256; i += 4 {
			c0, c1, c2, c3 := count[i], count[i+1], count[i+2], count[i+3]
			count[i], count[i+1] = sum, sum+c0
			count[i+2], count[i+3] = sum+c0+c1, sum+c0+c1+c2
			sum += (c0 + c1) + (c2 + c3)
		}
		for i, u := range srcK {
			bkt := (u >> shift) & 0xff
			q := count[bkt]
			count[bkt]++
			dst[q] = src[i]
			dstK[q] = u
		}
		src, dst = dst, src
		srcK, dstK = dstK, srcK
		passes++
	}
	// The eight-pass form always ended on the caller's own slice because eight is even. With
	// passes skipped the count can be ODD, and then the sorted indices are in the scratch —
	// copy them home, which the caller's contract requires.
	if passes%2 == 1 {
		copy(order, src)
	}
}

//perfscan:ignore PS3058 buildIdx docstring region; classic fit already swept
func (b *cartBuilder) initColumns(n, d int) {
	if b.regBits != nil {
		b.cols = [][]int{allIndices(n)}
		b.part = make([]int, n)
		b.radixTmpI = make([]int, n)
		return
	}
	b.cols = make([][]int, d)
	b.codes = make([][]uint16, d)
	base := make([]int, n*d)
	workers := min(d, runtime.GOMAXPROCS(0))
	if len(base) < treeSplitParWork {
		workers = 1
	}

	b.leftCntW = make([][]int, workers)
	b.partW = make([][]int, workers)
	for i := range workers {
		b.leftCntW[i] = make([]int, b.nClasses)
		b.partW[i] = make([]int, n)
	}
	b.leftCnt, b.part = b.leftCntW[0], b.partW[0]
	b.goLeft = make([]uint8, n)
	if !b.regression {
		b.totCnt = make([]int, b.nClasses)
	}

	// Each feature has its own output column. Borrow the partition buffer
	// for radix indices until all column sorts have finished.
	sortWorkers := min(workers, max(1, len(base)/treeSplitParWork))
	parallel.Rows(sortWorkers, func(lo, hi int) {
		sorter := cartBuilder{x: b.x, ranks: b.ranks, sample: b.sample}
		if n < treeRadixCutoff {
			sorter.keyByID = make([]float64, n)
		} else {
			sorter.radixTmpI = b.partW[lo]
			sorter.radixKeys = make([]uint64, n)
			if b.ranks == nil {
				sorter.radixTmpK = make([]uint64, n)
			}
		}
		for f := lo * d / sortWorkers; f < hi*d/sortWorkers; f++ {
			col := base[f*n : (f+1)*n : (f+1)*n]
			for i := range col {
				col[i] = i
			}
			sorter.radixByFeature(col, f)
			b.cols[f] = col
			b.codes[f] = b.tieCodes(col, f)
		}
	})
	b.buildCLogC(n)
	b.allFeats = make([]int, d)
	for i := range b.allFeats {
		b.allFeats[i] = i
	}
	if b.cfg.maxFeatures > 0 && b.cfg.maxFeatures < d {
		b.featPool = make([]int, d)
		b.featSub = make([]int, b.cfg.maxFeatures)
	}
}

// Exact runs are worth encoding when at least one eighth of the
// column repeats. Require a strict gap between distinct values so the
// same codes remain valid after any stable partition. In particular,
// a chain of near ties can become separable when its middle disappears.
func (b *cartBuilder) tieCodes(order []int, f int) []uint16 {
	n := len(order)
	if n < 8 || n > 1<<16 {
		return nil
	}
	ties := 0
	prev := b.x[order[0]][f]
	if math.IsNaN(prev) || math.IsInf(prev, 0) {
		return nil
	}
	for _, id := range order[1:] {
		x := b.x[id][f]
		if x == prev {
			ties++
		} else if !(x-prev > featureThreshold) || math.IsInf(x, 0) {
			return nil
		}
		prev = x
	}
	if ties < n/8 {
		return nil
	}
	codes := make([]uint16, n)
	prev = b.x[order[0]][f]
	var code uint16
	for _, id := range order {
		x := b.x[id][f]
		if x != prev {
			code++
			prev = x
		}
		codes[id] = code
	}
	return codes
}

// partition stably separates the sorted columns at the winning split.
// Terminal children only read column zero for their leaf statistics.
// Skip rewriting the winning column when the left rows form a prefix.
func (b *cartBuilder) partition(start, end, feat int, thr float64, terminal bool) int {
	d := len(b.cols)
	mid := start
	ordered := true
	for rank, sample := range b.cols[feat][start:end] {
		var left uint8
		if b.x[sample][feat] <= thr {
			left = 1
			if rank != mid-start {
				ordered = false
			}
		}
		b.goLeft[sample] = left
		mid += int(left)
	}
	if terminal || max(mid-start, end-mid) < max(b.cfg.minSamplesSplit, 2*b.cfg.minSamplesLeaf) {
		d = 1
	}
	if !ordered {
		feat = -1
	}
	if len(b.partW) > 1 && d > 1 && d*(end-start) >= treeSplitParWork {
		parallel.Rows(len(b.partW), func(lo, hi int) {
			for c := lo; c < hi; c++ {
				f0 := c * d / len(b.partW)
				f1 := (c + 1) * d / len(b.partW)
				b.partitionColumns(start, end, feat, f0, f1, b.partW[c])
			}
		})
		return mid
	}
	b.partitionColumns(start, end, feat, 0, d, b.part)
	return mid
}

// Pass the scratch explicitly so serial nodes need no heap closure.
func (b *cartBuilder) partitionColumns(start, end, skip, f0, f1 int, part []int) {
	for f := f0; f < f1; f++ {
		if f == skip {
			continue
		}
		col := b.cols[f][start:end]
		left, right := 0, 0
		for _, sample := range col {
			// Only the chosen cursor advances. The other store is overwritten
			// on its next iteration. left never passes the input cursor.
			col[left] = sample
			part[right] = sample
			side := int(b.goLeft[sample])
			left += side
			right += 1 - side
		}
		copy(col[left:], part[:right])
	}
}

// allIndices returns the slice [0, 1, …, n-1].
func allIndices(n int) []int {
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	return idx
}

// checkX validates X shape against the builder's feature count and returns d.
func validateXY(x [][]float64, n, ylen int) (int, error) {
	if n == 0 || ylen != n {
		return 0, fmt.Errorf("classic: bad shapes n=%d len(y)=%d", n, ylen)
	}
	d := len(x[0])
	if d == 0 {
		return 0, fmt.Errorf("classic: X has zero features")
	}
	for _, row := range x {
		if len(row) != d {
			return 0, fmt.Errorf("classic: ragged X")
		}
	}
	return d, nil
}

func (b *cartBuilder) stop(n, depth int, imp float64) bool {
	return imp <= 1e-12 || (b.cfg.maxDepth >= 0 && depth >= b.cfg.maxDepth) || n < b.cfg.minSamplesSplit || n < 2*b.cfg.minSamplesLeaf
}

// build grows the tree over the node's sample range cols[·][start:end] at the
// given depth. The three column-order-independent aggregates (mean/majority/
// impurity) read column 0's sub-range as the node's sample set.
func (b *cartBuilder) build(start, end, depth int) *cartNode {
	samples := b.cols[0][start:end]
	n := end - start
	node := b.newNode()
	var imp float64
	if b.regression {
		if b.regBits != nil {
			samples = b.firstColumn(samples)
		}
		node.value = b.mean(samples)
		imp = b.variance(samples, node.value)
	} else {
		// Fuse the leaf-class and impurity histograms: both scanned samples to
		// rebuild the identical totCnt. classifyCounts does it once.
		node.predClass, imp = b.classifyCounts(samples)
	}

	// Stopping rules mirror scikit-learn's DepthFirstTreeBuilder (§C21).
	if b.stop(n, depth, imp) {
		node.predClass = b.leafClass(node.predClass, n)
		return node
	}

	feat, thr, ok := b.bestSplit(start, end)
	if !ok {
		node.predClass = b.leafClass(node.predClass, n)
		return node // no admissible split (e.g. constant features)
	}

	var mid int
	if b.regBits != nil {
		mid = start + b.partitionIdx(b.cols[0][start:end], feat, thr)
	} else {
		mid = b.partition(start, end, feat, thr, b.cfg.maxDepth >= 0 && depth+1 >= b.cfg.maxDepth)
	}
	node.leaf = false
	node.feature = feat
	node.threshold = thr
	node.left = b.build(start, mid, depth+1)
	node.right = b.build(mid, end, depth+1)
	return node
}

// cartSlabSize is how many nodes one chunk holds. Large enough that most trees need only a few
// chunks, small enough that a shallow tree does not reserve much more than it uses.
const cartSlabSize = 256

// newNode hands out a node from a chunked slab instead of allocating one apiece. A CART fit
// allocates one node per node, which after the sort and partition fixes was the single largest
// remaining source in a forest fit.
//
// The chunk is replaced, never grown: a new one is made the moment the current is full, so append
// can never reallocate. That is a MEMORY argument, not a correctness one — a doubling slab was
// measured and is perfectly correct, because nodes are only ever written through the pointer
// newNode returned and never re-indexed through the slab. What it costs is memory: every growth
// copies the nodes so far, and the abandoned arrays stay alive since the tree points into them.
// Measured on the forest fit, doubling against fixed chunks: 80.3 MB against 59.1 MB.
//
// Chunks live as long as any node points into them, which is exactly the tree's lifetime, and a
// builder is per-tree so no chunk is ever shared between trees.
func (b *cartBuilder) newNode() *cartNode {
	if len(b.nodeSlab) == cap(b.nodeSlab) {
		b.nodeSlab = make([]cartNode, 0, cartSlabSize)
	}
	b.nodeSlab = append(b.nodeSlab, cartNode{leaf: true})
	return &b.nodeSlab[len(b.nodeSlab)-1]
}

// buildIdx is the per-node split-finding path used when feature subsampling is
// active (random forests). It carries an explicit sample-index slice and sorts
// only the sampled features at each node (cheaper than maintaining all d presort
// columns when only √d are examined per split). Split decisions and the RNG
// feature-subsample sequence are identical to the original builder, so forest
// goldens stay bit-exact.
func (b *cartBuilder) buildIdx(idx []int, depth int) forestNode {
	n := len(idx)
	var node forestNode
	var imp float64
	if b.regression {
		node.value = b.mean(idx)
		imp = b.variance(idx, node.value)
	} else {
		class, impurity := b.classifyCounts(idx)
		node.value, imp = float64(class), impurity
	}

	if b.stop(n, depth, imp) {
		if b.soft != nil {
			node.value = float64(b.leafClass(int(node.value), n))
		}
		return node
	}

	feat, thr, ok := b.bestSplitIdx(idx)
	if !ok {
		if b.soft != nil {
			node.value = float64(b.leafClass(int(node.value), n))
		}
		return node
	}

	mid := b.partitionIdx(idx, feat, thr)
	left, right := idx[:mid], idx[mid:]
	// Reserve adjacent slots before descending. Recursion can grow the
	// slice, so write through the current header once both children return.
	slot := len(b.scratch.nodes)
	b.scratch.nodes = append(b.scratch.nodes, forestNode{}, forestNode{})
	leftNode := b.buildIdx(left, depth+1)
	rightNode := b.buildIdx(right, depth+1)
	b.scratch.nodes[slot], b.scratch.nodes[slot+1] = leftNode.at(slot), rightNode.at(slot+1)
	return forestNode{left: uint32(slot), feature: uint32(feat), value: thr}
}

func (b *cartBuilder) partitionIdx(idx []int, feat int, thr float64) int {
	// Sorting is finished. Reuse its temporary buffer for the right
	// child while compacting the left child into the consumed prefix.
	// Copy the right child back before descending so both orders survive.
	rbuf := b.radixTmpI[:len(idx)]
	mid, r := 0, 0
	for _, i := range idx {
		if b.x[i][feat] <= thr {
			idx[mid] = i
			mid++
		} else {
			rbuf[r] = i
			r++
		}
	}
	copy(idx[mid:], rbuf[:r])
	return mid
}

// bestSplitIdx finds the best split over an explicit index slice, sorting each
// sampled feature into the reused sortBuf. Same tie-breaks as bestSplit.
func (b *cartBuilder) bestSplitIdx(idx []int) (feat int, thr float64, ok bool) {
	if b.regBits != nil {
		return b.bestRegressionBits(idx)
	}
	if b.binary != nil {
		return b.bestBitSubset(idx)
	}
	d := len(b.x[0])
	bestCost := math.Inf(1)
	minLeaf := b.cfg.minSamplesLeaf
	// classifyCounts has already filled the histogram for this node.
	// Sweeps only read it, and recursion starts after all sweeps finish.
	total := b.totCnt
	for _, f := range b.candidateFeatures(d) {
		order := b.sortBuf[:len(idx)]
		copy(order, idx)
		b.radixByFeature(order, f)
		cost, cut, found := b.sweepInto(order, f, minLeaf, total, b.leftCnt, bestCost)
		if found && cost < bestCost {
			bestCost = cost
			feat = f
			a := b.x[order[cut-1]][f]
			c := b.x[order[cut]][f]
			thr = (a + c) / 2
			if thr == c || math.IsInf(thr, 0) {
				thr = a
			}
			ok = true
			if b.optimalGini(cost, len(order)) {
				break
			}
		}
	}
	return feat, thr, ok
}

// candidateFeatures returns the feature indices considered at a split: all of
// them, or a random maxFeatures-sized subset (ascending, so the split tie-break
// still favours the lowest feature index among the sampled set).
//
//perfscan:ignore PS3058 impurityCounts; already clogc-table optimal
func (b *cartBuilder) candidateFeatures(d int) []int {
	if b.cfg.maxFeatures <= 0 || b.cfg.maxFeatures >= d {
		if len(b.allFeats) != d {
			b.allFeats = make([]int, d)
			for i := range b.allFeats {
				b.allFeats[i] = i
			}
		}
		return b.allFeats // reused ascending [0..d)
	}
	// partial Fisher–Yates draw of maxFeatures distinct indices. The RNG call
	// sequence is identical to the original (same intn args in the same order),
	// so forest goldens are unaffected; only the buffers are now reused.
	m := b.cfg.maxFeatures
	if len(b.featPool) != d {
		b.featPool = make([]int, d)
	}
	if len(b.featSub) != m {
		b.featSub = make([]int, m)
	}
	pool := b.featPool
	for i := range pool {
		//perfscan:ignore PS6024 resource class; already reused buffers
		pool[i] = i
	}
	for i := 0; i < m; i++ {
		j := i + b.rng.intn(d-i)
		pool[i], pool[j] = pool[j], pool[i]
	}
	copy(b.featSub, pool[:m])
	sort.Ints(b.featSub)
	return b.featSub
}

// bestSplit finds the (feature, threshold) minimising the weighted child
// impurity over the node range [start,end). Ties break to the lowest feature
// index then lowest threshold — the deterministic reduction of scikit-learn's
// tie-break on unique-optimum data. The per-feature order comes from the presort
// (cols[f]); no per-node sort is performed.
func (b *cartBuilder) bestSplit(start, end int) (feat int, thr float64, ok bool) {
	if b.regBits != nil {
		return b.bestRegressionBits(b.cols[0][start:end])
	}
	d := len(b.x[0])
	bestCost := math.Inf(1)
	minLeaf := b.cfg.minSamplesLeaf
	feats := b.candidateFeatures(d)
	// classifyCounts has already filled the histogram for this node.
	// Sweeps only read it, and recursion starts after all sweeps finish.
	total := b.totCnt
	// FEATURES ARE INDEPENDENT at a node: each sweep reads its own presorted column plus the
	// shared read-only y, and writes only its own scratch. The GBM builder has fanned this out
	// since it was written; the CART builder never did, and a whole tree fit scaled at 1.01x
	// on twelve cores because of it.
	//
	// The reduction reproduces the serial winner EXACTLY. The serial loop visits features in
	// ascending order and takes a new best only on strict <, so the lowest feature wins a tie;
	// the parallel version keeps that by having each chunk apply the same rule within itself
	// and then folding the chunks in ascending order with the same strict <.
	if len(b.leftCntW) > 1 && len(feats) > 1 && len(feats)*(end-start) >= treeSplitParWork {
		return b.bestSplitParallel(feats, start, end, minLeaf, total)
	}
	for _, f := range feats {
		order := b.cols[f][start:end]
		cost, cut, found := b.sweepInto(order, f, minLeaf, total, b.leftCnt, bestCost)
		if found && cost < bestCost {
			bestCost = cost
			feat = f
			a := b.x[order[cut-1]][f]
			c := b.x[order[cut]][f]
			thr = (a + c) / 2
			// guard against the midpoint rounding up to the right value
			if thr == c || math.IsInf(thr, 0) {
				thr = a
			}
			ok = true
			if b.optimalGini(cost, len(order)) {
				break
			}
		}
	}
	return feat, thr, ok
}

// treeSplitParWork gates the parallel feature scan: fork only when the node's features-times-
// rows work amortizes the spawn. Upper nodes carry most of the rows and are few, so the gate
// forks those and leaves the many small ones alone.
//
//perfscan:ignore PS6023 majority argmax; resource class, reused totCnt
const treeSplitParWork = 1 << 14

// bestSplitParallel scans contiguous feature chunks concurrently, each with its own scratch,
// then folds the chunk winners in ascending chunk order with the same strict < the serial loop
// uses — so the chosen split is identical, ties included.
func (b *cartBuilder) bestSplitParallel(feats []int, start, end, minLeaf int,
	total []int) (feat int, thr float64, ok bool) {
	nw := len(b.leftCntW)
	if nw > len(feats) {
		nw = len(feats)
	}
	type winner struct {
		cost float64
		feat int
		thr  float64
		ok   bool
	}
	out := make([]winner, nw)
	parallel.Rows(nw, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			f0 := c * len(feats) / nw
			f1 := (c + 1) * len(feats) / nw
			w := winner{cost: math.Inf(1)}
			for _, f := range feats[f0:f1] {
				order := b.cols[f][start:end]
				cost, cut, found := b.sweepInto(order, f, minLeaf, total, b.leftCntW[c], w.cost)
				if found && cost < w.cost {
					a := b.x[order[cut-1]][f]
					cv := b.x[order[cut]][f]
					t := (a + cv) / 2
					if t == cv || math.IsInf(t, 0) {
						t = a
					}
					w = winner{cost: cost, feat: f, thr: t, ok: true}
					if b.optimalGini(cost, len(order)) {
						break
					}
				}
			}
			out[c] = w
		}
	})
	bestCost := math.Inf(1)
	for _, w := range out { // ascending chunk order, strict < ⇒ lowest feature wins ties
		if w.ok && w.cost < bestCost {
			bestCost, feat, thr, ok = w.cost, w.feat, w.thr, true
		}
	}
	return feat, thr, ok
}

// Within this range the squared integer counts are exactly representable.
// A zero Gini cost cannot be improved and later features lose ties.
func (b *cartBuilder) optimalGini(cost float64, n int) bool {
	return cost == 0 && !b.regression && b.cfg.criterion == Gini && n <= 1<<26
}

// Keep the original ordered comparison even for nonfinite values.
func (b *cartBuilder) nearTie(order []int, f, p int) bool {
	return b.x[order[p]][f]-b.x[order[p-1]][f] <= featureThreshold
}

// sweepInto reports only cuts strictly better than the incumbent.
// Without tie codes, gather the feature pair only for a potential
// winner. Impurity sums depend on the target and sample order alone.
func (b *cartBuilder) sweepInto(order []int, f, minLeaf int, total []int,
	leftCnt []int, incumbent float64) (bestCost float64, cut int, found bool) {
	n := len(order)
	if n < 2 {
		return incumbent, 0, false
	}
	minLeaf = max(1, minLeaf)
	bestCost = incumbent
	var codes []uint16
	if b.codes != nil {
		codes = b.codes[f]
		if codes != nil && codes[order[0]] == codes[order[n-1]] {
			return bestCost, 0, false
		}
	}
	if b.regression {
		var totSum, totSq float64
		for _, i := range order {
			v := b.yf[i]
			totSum += v
			totSq += v * v
		}
		var lSum, lSq float64
		//perfscan:ignore PS3068 label-encode map pos[]; one-time O(n) per fit
		for p := 1; p <= n-minLeaf; p++ {
			v := b.yf[order[p-1]]
			lSum += v
			lSq += v * v
			if p < minLeaf {
				continue
			}
			if codes != nil && codes[order[p]] == codes[order[p-1]] {
				continue
			}
			nl := float64(p)
			nr := float64(n - p)
			costL := lSq - lSum*lSum/nl
			costR := (totSq - lSq) - (totSum-lSum)*(totSum-lSum)/nr
			if c := costL + costR; c < bestCost && (codes != nil || !b.nearTie(order, f, p)) {
				bestCost, cut, found = c, p, true
			}
		}
		return bestCost, cut, found
	}
	// classification — total (this node's class counts) is feature-invariant, so
	// the caller computes it once per node and passes it in (integer counts are
	// order-independent → bit-identical to the old per-feature recount). Only the
	// per-split left buffer is rebuilt here.
	left := leftCnt
	for k := range left {
		left[k] = 0
	}
	if b.cfg.criterion != Entropy {
		// Gini: maintain Σleft[k]² and Σright[k]² incrementally. Moving one sample across
		// the split increments exactly one class count, so each sum updates in O(1) — the
		// left gains 2v+1 (=(v+1)²−v²) and the right loses 2·rc−1 — instead of the O(classes)
		// rescan weightedImpurityClf/Comp did at every candidate. The counts are integers
		// whose squared sums stay well under 2^53, so the running float64 totals equal the
		// freshly-summed ones bit-for-bit, and the cost is formed with the same op order as
		// weightedImpurityClf/Comp (pf·(1−Σ/pf²)); the chosen split is therefore identical to
		// the per-point rescan.
		var sumLeftSq, sumRightSq float64
		for k := range total {
			tf := float64(total[k])
			sumRightSq += tf * tf
		}
		//perfscan:ignore PS3068 stale line (struct field); label-encode one-time
		for p := 1; p <= n-minLeaf; p++ {
			c := b.yi[order[p-1]]
			v := left[c]
			rc := total[c] - v
			sumLeftSq += float64(2*v + 1)
			sumRightSq += float64(1 - 2*rc)
			left[c] = v + 1
			if p < minLeaf {
				continue
			}
			if codes != nil && codes[order[p]] == codes[order[p-1]] {
				continue
			}
			pf := float64(p)
			nrf := float64(n - p)
			cost := pf*(1-sumLeftSq/(pf*pf)) + nrf*(1-sumRightSq/(nrf*nrf))
			if cost < bestCost && (codes != nil || !b.nearTie(order, f, p)) {
				bestCost, cut, found = cost, p, true
			}
		}
		return bestCost, cut, found
	}
	// Moving one sample changes four c*log(c) terms. The estimate
	// screens only clear losers. Recompute the original ordered cost
	// for every competitive split, including ties.
	//
	// All terms and partial sums have scale at most n*log(n).
	// Both paths start with identical cached terms. Each transfer
	// takes fewer than ten rounded operations, and each ordered sum
	// has at most n nonzero terms. Allow 1024 binary64 epsilons per
	// sample and disable screening outside the bounded range.
	estimate := b.clogc[n]
	for _, c := range total {
		estimate -= b.clogc[c]
	}
	margin := 0x1p-42 * float64(n) * b.clogc[n]
	if n > 1<<30 {
		margin = math.Inf(1)
	}
	for p := 1; p <= n-minLeaf; p++ {
		c := b.yi[order[p-1]]
		v := left[c]
		rc := total[c] - v
		left[c] = v + 1
		estimate += (b.delta[p-1] - b.delta[n-p]) + (b.delta[rc-1] - b.delta[v])
		if p < minLeaf || estimate > bestCost+margin {
			continue
		}
		if codes != nil {
			if codes[order[p]] == codes[order[p-1]] {
				continue
			}
		} else if b.nearTie(order, f, p) {
			continue
		}
		cost := b.weightedImpurityClf(left, p) + b.weightedImpurityClfComp(left, total, n-p)
		if cost < bestCost {
			bestCost, cut, found = cost, p, true
		}
	}
	return bestCost, cut, found
}

// weightedImpurityClf returns nL·impurity(left counts).
func (b *cartBuilder) weightedImpurityClf(counts []int, n int) float64 {
	if b.cfg.criterion == Entropy {
		// n·H = clogc[n] − Σ clogc[cₖ] directly (matches weightedImpurityClfComp).
		w := b.clogc[n]
		for _, c := range counts {
			w -= b.clogc[c]
		}
		return w
	}
	return float64(n) * b.impurityCounts(counts, n)
}

// weightedImpurityClfComp returns nR·impurity(total−left counts) without
// allocating the right-count slice.
func (b *cartBuilder) weightedImpurityClfComp(left, total []int, n int) float64 {
	if n == 0 {
		return 0
	}
	var acc float64
	nf := float64(n)
	switch b.cfg.criterion {
	case Entropy:
		// Weighted entropy n·H = n·ln n − Σₖ cₖ·ln cₖ = clogc[n] − Σ clogc[cₖ]; the cₖ
		// are integer class counts, so this needs no per-split math.Log. Returned directly
		// (this function's contract is the n-weighted impurity), skipping the ×nf below.
		w := b.clogc[n]
		for k := range total {
			w -= b.clogc[total[k]-left[k]]
		}
		return w
	default: // Gini
		var sq float64
		for k := range total {
			c := float64(total[k] - left[k])
			sq += c * c
		}
		acc = 1 - sq/(nf*nf)
	}
	return nf * acc
}

// impurityCounts computes the (unweighted) impurity of a set given its class counts.
func (b *cartBuilder) impurityCounts(counts []int, n int) float64 {
	if n == 0 {
		return 0
	}
	nf := float64(n)
	if b.cfg.criterion == Entropy {
		// H = (n·ln n − Σ cₖ·ln cₖ)/n = (clogc[n] − Σ clogc[cₖ]) / n (no per-node math.Log).
		w := b.clogc[n]
		for _, c := range counts {
			w -= b.clogc[c]
		}
		return w / nf
	}
	var sq float64
	for _, c := range counts {
		cf := float64(c)
		sq += cf * cf
	}
	return 1 - sq/(nf*nf)
}

// classifyCounts scans idx ONCE into the reused totCnt buffer and derives both
// the majority class (argmax, ties broken to the lowest index) and the node
// impurity from that single histogram. build/buildIdx previously called
// majority(idx) then impurity(idx), each re-zeroing and re-filling the identical
// counts — one scan replaces two. Bit-identical: the argmax and impurityCounts
// see exactly the counts the two-scan form produced.
func (b *cartBuilder) classifyCounts(idx []int) (predClass int, imp float64) {
	counts := b.totCnt
	for k := range counts {
		counts[k] = 0
	}
	for _, i := range idx {
		counts[b.yi[i]]++
	}
	best, bc := 0, -1
	//perfscan:ignore PS3068 stale line past EOF; classic fit swept
	for k, c := range counts {
		if c > bc {
			bc, best = c, k
		}
	}
	return best, b.impurityCounts(counts, len(idx))
}

// impurity returns the node impurity over sample indices (used for the pure-node
// stopping rule).
func (b *cartBuilder) impurity(idx []int) float64 {
	if b.regression {
		return b.variance(idx, b.mean(idx))
	}
	counts := b.totCnt
	for k := range counts {
		counts[k] = 0
	}
	for _, i := range idx {
		counts[b.yi[i]]++
	}
	return b.impurityCounts(counts, len(idx))
}

func (b *cartBuilder) variance(idx []int, mean float64) float64 {
	var v float64
	for _, i := range idx {
		delta := b.yf[i] - mean
		v += delta * delta
	}
	return v / float64(len(idx))
}

func (b *cartBuilder) mean(idx []int) float64 {
	var s float64
	//perfscan:ignore PS3010 stale line past EOF; sweep already O(1)-incremental
	for _, i := range idx {
		s += b.yf[i]
	}
	return s / float64(len(idx))
}

// majority returns the argmax class index, ties broken to the lowest index
// (matching numpy.argmax / scikit-learn).
func (b *cartBuilder) majority(idx []int) int {
	counts := b.totCnt
	for k := range counts {
		counts[k] = 0
	}
	for _, i := range idx {
		counts[b.yi[i]]++
	}
	best, bc := 0, -1
	//perfscan:ignore PS3068 stale line past EOF; label-encode map one-time
	for k, c := range counts {
		if c > bc {
			bc, best = c, k
		}
	}
	return best
}

// --- public classifier --------------------------------------------------------

// DecisionTreeClassifier is a CART decision tree for classification (Breiman
// 1984, §C18). Fit greedily splits on the (feature, threshold) that most reduces
// [Gini] (default) or [Entropy] impurity until a stopping rule fires; Predict
// routes each row to a leaf and returns its majority class.
//
// Splits use the rule X[feature] ≤ threshold ⇒ left child, with the threshold
// at the midpoint of adjacent sorted feature values — matching scikit-learn.
type DecisionTreeClassifier struct {
	root     *cartNode
	nodes    forestTree // root in prediction layout
	levels   int        // number of levels including leaves, zero for compact traversal
	classes  []int      // sorted distinct labels; leaf.predClass indexes into this
	nFeature int
	cfg      cartConfig
}

// NewDecisionTreeClassifier constructs an unfitted classifier. Defaults match
// scikit-learn: [Gini] impurity, unlimited depth, minSamplesSplit=2,
// minSamplesLeaf=1. Configure with [WithMaxDepth], [WithMinSamplesLeaf],
// [WithMinSamplesSplit] and [WithCriterion].
func NewDecisionTreeClassifier(opts ...TreeOption) *DecisionTreeClassifier {
	cfg := defaultTreeConfig(false)
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.criterion == MSE {
		cfg.criterion = Gini // MSE is regression-only; fall back to the default
	}
	return &DecisionTreeClassifier{cfg: cfg}
}

// Fit grows the tree from X[n][d] and integer labels y[n]. Labels may be any
// non-negative-or-negative integers; the sorted distinct set defines the classes
// and Predict returns labels from that set. Errors on empty or mismatched input.
func (m *DecisionTreeClassifier) Fit(x [][]float64, y []int) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	classes, indices := encodeLabels(y)
	b := cartBuilder{x: x, yi: indices, nClasses: len(classes), cfg: m.cfg}
	b.binary = newCartBits(x, len(classes))
	if b.binary != nil {
		m.root = b.buildBits(len(x), d)
	} else {
		var sparse *CSR
		if len(x) >= 128 && len(x) <= 1<<26 && d >= 64 && d <= binaryMaxFeatures {
			sparse = compressSparseRows(x)
		}
		if sparse != nil {
			m.root = b.buildSparseTree(*sparse)
			releaseCompressedRows(sparse)
		} else {
			b.initColumns(len(x), d)
			m.root = b.build(0, len(x), 0)
		}
	}
	m.nodes, m.levels = cartLayout(m.root, true)
	m.classes = classes
	m.nFeature = d
	return nil
}

// Predict returns the predicted label for each row of X. It errors if called
// before Fit or if a row's width does not match the training data.
func (m *DecisionTreeClassifier) Predict(x [][]float64) ([]int, error) {
	if m.nodes == nil {
		return nil, fmt.Errorf("classic: DecisionTreeClassifier.Predict before Fit")
	}
	for i, row := range x {
		if len(row) != m.nFeature {
			return nil, fmt.Errorf("classic: row %d width %d, want %d", i, len(row), m.nFeature)
		}
	}
	out := make([]int, len(x))
	if cartSerial(len(x), m.levels-1) {
		m.predictRows(x, out)
		return out, nil
	}
	// Rows are independent, so the partition cannot change a result.
	parallel.Rows(len(x), func(lo, hi int) { m.predictRows(x[lo:hi], out[lo:hi]) })
	return out, nil
}

func (m *DecisionTreeClassifier) predictRows(x [][]float64, out []int) {
	if m.levels > 0 {
		cartLevels(m.nodes, m.levels-1, x, out, m.classes)
		return
	}
	if len(x) < 8 {
		for i, row := range x {
			out[i] = m.classes[int(m.nodes.predict(row))]
		}
		return
	}
	var leaf [walkBlock]float64
	for len(x) > 0 {
		n := min(len(x), walkBlock)
		m.nodes.leavesRows(0, x[:n], &leaf)
		for i, value := range leaf[:n] {
			out[i] = m.classes[int(value)]
		}
		x, out = x[n:], out[n:]
	}
}

// --- public regressor ---------------------------------------------------------

// DecisionTreeRegressor is a CART decision tree for regression (Breiman 1984,
// §C18). Fit greedily splits on the (feature, threshold) that most reduces
// within-child target variance ([MSE]); Predict returns each leaf's mean target.
type DecisionTreeRegressor struct {
	root     *cartNode
	nodes    forestTree // root in prediction layout
	levels   int        // number of levels including leaves, zero for compact traversal
	nFeature int
	cfg      cartConfig
}

// NewDecisionTreeRegressor constructs an unfitted regressor. Defaults match
// scikit-learn: [MSE] impurity, unlimited depth, minSamplesSplit=2,
// minSamplesLeaf=1. Configure with [WithMaxDepth], [WithMinSamplesLeaf] and
// [WithMinSamplesSplit].
func NewDecisionTreeRegressor(opts ...TreeOption) *DecisionTreeRegressor {
	cfg := defaultTreeConfig(true)
	for _, o := range opts {
		o(&cfg)
	}
	cfg.criterion = MSE // regression is always variance-based
	return &DecisionTreeRegressor{cfg: cfg}
}

// Fit grows the tree from X[n][d] and real targets y[n]. Errors on empty or
// mismatched input.
func (m *DecisionTreeRegressor) Fit(x [][]float64, y []float64) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	b := cartBuilder{x: x, yf: y, regression: true, cfg: m.cfg, regBits: newRegressionBits(regressionCodes(x), len(x), d)}
	var sparse *CSR
	if b.regBits == nil && len(x) >= 128 && len(x) <= 1<<24 && d >= 64 && d <= binaryMaxFeatures && screenRegressionTargets(y) {
		sparse = compressSparseRows(x)
	}
	if sparse != nil {
		m.root = b.buildSparseRegression(*sparse)
		releaseCompressedRows(sparse)
	} else {
		b.initColumns(len(x), d)
		m.root = b.build(0, len(x), 0)
	}
	m.nodes, m.levels = cartLayout(m.root, false)
	m.nFeature = d
	return nil
}

// Predict returns the predicted value for each row of X. It errors if called
// before Fit or if a row's width does not match the training data.
func (m *DecisionTreeRegressor) Predict(x [][]float64) ([]float64, error) {
	if m.nodes == nil {
		return nil, fmt.Errorf("classic: DecisionTreeRegressor.Predict before Fit")
	}
	for i, row := range x {
		if len(row) != m.nFeature {
			return nil, fmt.Errorf("classic: row %d width %d, want %d", i, len(row), m.nFeature)
		}
	}
	out := make([]float64, len(x))
	if cartSerial(len(x), m.levels-1) {
		m.predictRows(x, out)
		return out, nil
	}
	// Rows are independent, so the partition cannot change a result.
	parallel.Rows(len(x), func(lo, hi int) { m.predictRows(x[lo:hi], out[lo:hi]) })
	return out, nil
}

func (m *DecisionTreeRegressor) predictRows(x [][]float64, out []float64) {
	if m.levels > 0 {
		cartLevels(m.nodes, m.levels-1, x, out, nil)
		return
	}
	if len(x) < 8 {
		for i, row := range x {
			out[i] = m.nodes.predict(row)
		}
		return
	}
	var leaf [walkBlock]float64
	for len(x) > 0 {
		n := min(len(x), walkBlock)
		m.nodes.leavesRows(0, x[:n], &leaf)
		copy(out[:n], leaf[:n])
		x, out = x[n:], out[n:]
	}
}

// encodeLabels returns the sorted distinct labels and, for each sample, its
// index into that slice.
func encodeLabels(y []int) (classes []int, idx []int) {
	// Dense integer classes are common. Use a stack table for small spans
	// and keep arbitrary labels (including both integer extremes) on the
	// map path. Unsigned subtraction represents the full span without wrap.
	if len(y) > 0 {
		lo, hi := y[0], y[0]
		for _, v := range y {
			lo = min(lo, v)
			hi = max(hi, v)
		}
		var positions [256]uint8
		if uint(hi)-uint(lo) < uint(len(positions)) {
			count := 0
			for _, v := range y {
				if positions[v-lo] == 0 {
					positions[v-lo] = 1
					count++
				}
			}
			classes = make([]int, 0, count)
			for offset, present := range positions[:hi-lo+1] {
				if present != 0 {
					positions[offset] = uint8(len(classes))
					classes = append(classes, lo+offset)
				}
			}
			idx = make([]int, len(y))
			for i, v := range y {
				idx[i] = int(positions[v-lo])
			}
			return classes, idx
		}
	}
	seen := map[int]struct{}{}
	for _, v := range y {
		seen[v] = struct{}{}
	}
	classes = make([]int, 0, len(seen))
	for v := range seen {
		classes = append(classes, v)
	}
	sort.Ints(classes)
	pos := make(map[int]int, len(classes))
	for i, v := range classes {
		pos[v] = i
	}
	idx = make([]int, len(y))
	//perfscan:ignore PS3003 stale line past EOF; classic fit already swept
	for i, v := range y {
		idx[i] = pos[v]
	}
	return classes, idx
}
