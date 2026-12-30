package classic

import (
	"cmp"
	"math"
	"runtime"
	"slices"
	"sort"
	"sync"
)

// ballTree is an exact spatial index over a fixed set of training points,
// built once and reused for every query. It answers two kinds of
// proximity question far faster than the brute-force O(n) scan the classic
// estimators used before:
//
//   - kNN(query, k): the k nearest training points (ranked by ascending
//     distance, ties broken by ascending training index);
//   - radius(query, eps): every training point within eps of the query.
//
// A ball tree recursively partitions the points into nested hyper-spheres
// ("balls"): each node stores the mean of its points and their maximum
// distance from that center. A query prunes an entire subtree whenever the sphere's
// nearest possible point is farther than the current search bound (the
// triangle inequality: for any point p inside a ball of centre c and radius r,
// dist(q,p) ≥ dist(q,c) − r). Unlike a KD-tree, the balls adapt to the data's
// shape, so pruning stays effective at the d≈20 dimensionalities where axis-
// aligned KD-tree splits collapse to brute force (Omohundro, "Five Balltree
// Construction Algorithms", 1989).
//
// The index is EXACT: it returns exactly the same neighbours a brute-force scan
// would, including the same tie-breaks. Pruning is done conservatively (a tiny
// slack on the bound), so floating-point rounding can only ever make the search
// visit a few extra nodes — never skip one that could hold a qualifying point.
// Every candidate point is then scored with the identical distance/predicate
// the brute-force path uses, so the selected set is bit-identical.
type ballTree struct {
	pts    [][]float64
	metric ballMetric
	root   *ballNode
	sorted func() *ballTree // lazy full-sort index for queries with unordered distances
}

// ballMetric selects the distance the tree measures with. It mirrors the two
// metrics the classic estimators expose (L2 and L1); both obey the triangle
// inequality, which the pruning relies on.
type ballMetric int

const (
	ballL2 ballMetric = iota // Euclidean, √Σ(aᵢ−bᵢ)²
	ballL1                   // Manhattan, Σ|aᵢ−bᵢ|
)

// ballLeafSize caps the number of points held directly in a leaf. Below this
// the linear scan of the leaf is cheaper than deeper tree structure; it also
// matches scikit-learn's default leaf_size=40 in spirit (we use a smaller value
// so even the modest golden datasets exercise real internal nodes).
//
//perfscan:ignore PS6023 leaf-size config constant, not a hot loop
const ballLeafSize = 16

type ballNode struct {
	centroid []float64
	radius   float64
	idx      []int // point indices held in this node (leaf only)
	left     *ballNode
	right    *ballNode
}

// buildBallTree constructs the index over pts under the given metric. It returns
// nil when n ≤ ballLeafSize: for such small sets a single brute-force scan is
// already optimal and the callers fall back to it, which keeps behaviour
// identical while skipping needless structure (the "auto" fallback).
func buildBallTree(pts [][]float64, metric ballMetric) *ballTree {
	if len(pts) <= ballLeafSize {
		return nil
	}
	return newBallTree(pts, metric, false)
}

func newBallTree(pts [][]float64, metric ballMetric, sortAll bool) *ballTree {
	bt := &ballTree{pts: pts, metric: metric}
	idx := make([]int, len(pts))
	for i := range idx {
		idx[i] = i
	}
	d := len(pts[0])
	b := ballBuilder{ballTree: bt, sortAll: sortAll, key: make([]float64, len(idx)), low: make([]float64, d), high: make([]float64, d)}
	if !sortAll {
		bt.sorted = sync.OnceValue(func() *ballTree { return newBallTree(pts, metric, true) })
	}
	bt.root = b.build(idx, runtime.GOMAXPROCS(0))
	return bt
}

// dist returns the point-to-point distance under the tree's metric. For L2 it
// is √Σ(aᵢ−bᵢ)², identical to knnDist(KNNEuclidean) and to the square root of
// DBSCAN's squared comparison — so neighbours the tree scores match the brute
// paths exactly.
func (bt *ballTree) dist(a, b []float64) float64 {
	switch bt.metric {
	case ballL1:
		var s float64
		//perfscan:ignore PS3010 small-d L1 distance reduction, classic-ML query path
		for i := range a {
			s += math.Abs(a[i] - b[i])
		}
		return s
	default: // ballL2
		var s float64
		for i := range a {
			d := a[i] - b[i]
			s += d * d
		}
		return math.Sqrt(s)
	}
}

// distSq returns the squared Euclidean distance or the Manhattan distance.
// These values are also used for centroid ordering and radius tests.
func (bt *ballTree) distSq(a, b []float64) float64 {
	if bt.metric == ballL1 {
		var s float64
		//perfscan:ignore PS3010 small-d L1 distSq reduction, classic-ML path
		for i := range a {
			s += math.Abs(a[i] - b[i])
		}
		return s
	}
	return squaredEuclidean(a, b)
}

func squaredEuclidean(a, b []float64) float64 {
	var s float64
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}

// squaredDistances4 interleaves four independent sums in feature order.
func squaredDistances4(x, a, b, c, d []float64) (sa, sb, sc, sd float64) {
	for j, v := range x {
		da, db := v-a[j], v-b[j]
		dc, dd := v-c[j], v-d[j]
		sa += da * da
		sb += db * db
		sc += dc * dc
		sd += dd * dd
	}
	return
}

func (bt *ballTree) toDist(sq float64) float64 {
	if bt.metric == ballL1 {
		return sq
	}
	return math.Sqrt(sq)
}

// A builder shares the point-indexed keys across disjoint subtrees. Each
// worker needs its own feature bounds while choosing a split.
type ballBuilder struct {
	*ballTree
	key, low, high []float64
	sortAll        bool
}

// build recursively partitions idx into a ball-tree node. It splits on the
// dimension of largest spread at the median coordinate — a standard,
// deterministic construction that keeps the two children balanced.
func (b ballBuilder) build(idx []int, workers int) *ballNode {
	n := &ballNode{}
	n.centroid, n.radius = b.enclose(idx)
	if len(idx) == len(b.key) && !b.sortAll {
		for _, x := range n.centroid {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				b.sortAll = true
				b.sorted = nil
				break
			}
		}
	}
	if len(idx) <= ballLeafSize {
		n.idx = idx
		return n
	}
	// Choose the split dimension: the one with the greatest coordinate spread.
	low, high := b.low, b.high
	for j := range low {
		low[j], high[j] = math.Inf(1), math.Inf(-1)
	}
	for _, id := range idx {
		for j, v := range b.pts[id][:len(low)] {
			if v < low[j] {
				low[j] = v
			}
			if v > high[j] {
				high[j] = v
			}
		}
	}
	splitDim, bestSpread := 0, -1.0
	for j, lo := range low {
		if spread := high[j] - lo; spread > bestSpread {
			bestSpread, splitDim = spread, j
		}
	}
	if bestSpread == 0 { // all points coincide — nothing to split on
		n.idx = idx
		return n
	}
	for _, id := range idx {
		b.key[id] = b.pts[id][splitDim]
	}
	if b.sortAll {
		sortBallIndices(idx, b.key)
	} else {
		partitionBallMedian(idx, b.key)
	}
	mid := len(idx) / 2
	// Parallelize only when both the point count and feature work amortize
	// a fork. The child budgets add up to the parent's worker limit.
	if workers > 1 && len(idx) >= 512 && len(idx)*len(low) >= 8192 {
		left := b
		left.low, left.high = make([]float64, len(low)), make([]float64, len(high))
		var wg sync.WaitGroup
		wg.Go(func() { n.left = left.build(idx[:mid], workers/2) })
		n.right = b.build(idx[mid:], workers-workers/2)
		wg.Wait()
	} else {
		n.left = b.build(idx[:mid], 1)
		n.right = b.build(idx[mid:], 1)
	}
	return n
}

// partitionBallMedian puts the lower half of idx before its upper half.
// Only the side containing the target rank needs further partitioning.
// Sort small partitions and fall back to sorting after a poor split to
// bound worst-case work on ordered, skewed or adversarial inputs.
func partitionBallMedian(idx []int, key []float64) {
	target := len(idx) / 2
	for len(idx) > 24 {
		first, middle, last := key[idx[0]], key[idx[len(idx)/2]], key[idx[len(idx)-1]]
		// Use the median of the first, middle and last keys as the pivot.
		pivot := max(min(first, middle), min(max(first, middle), last))
		left, right := 0, len(idx)-1
		for left <= right {
			for left <= right && key[idx[left]] < pivot {
				left++
			}
			for left <= right && key[idx[right]] > pivot {
				right--
			}
			if left <= right {
				idx[left], idx[right] = idx[right], idx[left]
				left++
				right--
			}
		}
		size := len(idx)
		switch {
		case target <= right:
			idx = idx[:right+1]
		case target >= left:
			target -= left
			idx = idx[left:]
		default:
			return
		}
		if len(idx) > size-size/8 {
			break
		}
	}
	sortBallIndices(idx, key)
}

func sortBallIndices(idx []int, key []float64) {
	slices.SortFunc(idx, func(a, b int) int {
		switch {
		case key[a] < key[b]:
			return -1
		case key[a] > key[b]:
			return 1
		default:
			return 0
		}
	})
}

// enclose returns the centroid (componentwise mean) of the given points and the
// radius of the smallest enclosing ball about that centroid under the metric.
func (bt *ballTree) enclose(idx []int) ([]float64, float64) {
	d := len(bt.pts[idx[0]])
	c := make([]float64, d)
	//perfscan:ignore PS1007 build-time centroid accumulation, one-time
	for _, i := range idx {
		p := bt.pts[i]
		for j := 0; j < d; j++ {
			c[j] += p[j]
		}
	}
	inv := 1.0 / float64(len(idx))
	for j := 0; j < d; j++ {
		c[j] *= inv
	}
	// sqrt is monotone + correctly-rounded, so max_i sqrt(distSq_i) == sqrt(max_i distSq_i)
	// bit-for-bit — rank by squared distance and take a single toDist, not one sqrt per point.
	var rsq float64
	for _, i := range idx {
		if dd := bt.distSq(c, bt.pts[i]); dd > rsq {
			rsq = dd
		}
	}
	return c, bt.toDist(rsq)
}

// pruneSlack is a tiny relative+absolute tolerance added to every pruning bound
// so floating-point rounding of the centroid distance and radius can never make
// the search prune a subtree that might still hold a qualifying point. Erring
// this way only ever visits a few extra nodes; the exact per-point test then
// discards any non-neighbour, keeping results bit-identical to brute force.
const pruneSlack = 1e-9

// --- k-nearest-neighbours -----------------------------------------------------

// kNN returns the k nearest points to query, ranked by ascending distance with
// ties broken by ascending index — identical to a full brute-force sort by
// (dist, idx) truncated to k. It assumes k ≤ n.
func (bt *ballTree) kNN(query []float64, k int) []neighbour {
	return bt.kNNInto(query, k, &knnHeap{})
}

// kNNInto is kNN with the heap supplied by the caller, so a batch of queries reuses one backing
// array instead of growing a fresh one per query (nil -> 1 -> 2 -> 4 -> 8 as consider appends).
// The result aliases h.items and stays valid only until the next call on the same heap.
//
// The final insertion sort orders the small heap by distance and point index.
func (bt *ballTree) kNNInto(query []float64, k int, h *knnHeap) []neighbour {
	// A NaN query gives every point an unordered distance. The heap then
	// retains points in visitation order, which depends on the full sort.
	if bt.sorted != nil && slices.ContainsFunc(query, math.IsNaN) {
		bt = bt.sorted()
	}
	h.reset(k)
	if bt.root != nil {
		bt.searchKNN(bt.root, query, h, bt.distSq(query, bt.root.centroid))
	}
	return h.ranked()
}

func (h *knnHeap) reset(k int) {
	if cap(h.items) < k {
		h.items = make([]neighbour, 0, k)
	}
	h.k, h.items, h.squaredLimit = k, h.items[:0], math.Inf(1)
}

func (h *knnHeap) ranked() []neighbour {
	out := h.items
	// Preserve the visitation order around unordered distances. For
	// ordinary large neighborhoods use an O(k log k) comparison sort.
	if len(out) > 48 && !slices.ContainsFunc(out, func(v neighbour) bool { return math.IsNaN(v.dist) }) {
		slices.SortFunc(out, compareNeighbors)
		return out
	}
	for i := 1; i < len(out); i++ {
		c := out[i]
		j := i - 1
		for ; j >= 0 && worseThan(out[j], c); j-- {
			out[j+1] = out[j]
		}
		out[j+1] = c
	}
	return out
}

// searchKNN takes dCent = bt.distSq(query, n.centroid) precomputed by the caller.
// Every internal node already computes both children's centroid distSq to order the
// visit, so threading that value in reuses it for the child's own prune test instead
// of recomputing a full d-dimensional distSq per node visit. Bit-identical: dCent is
// the exact value the recompute produced (same distSq call, same operands, same
// deterministic summation order).
func (bt *ballTree) searchKNN(n *ballNode, query []float64, h *knnHeap, dCent float64) {
	if n == nil {
		return
	}
	// Prune: nearest possible point in this ball is dist(query,centroid)−radius. The
	// heap stores the actual metric distances used for the radius bound.
	if h.full() {
		minDist := bt.toDist(dCent) - n.radius
		if minDist > h.worst()*(1+pruneSlack)+pruneSlack {
			return
		}
	}
	if n.idx != nil {
		ids := n.idx
		if bt.metric == ballL2 {
			for len(ids) >= 4 {
				a, b, c, d := ids[0], ids[1], ids[2], ids[3]
				da, db, dc, dd := squaredDistances4(query, bt.pts[a], bt.pts[b], bt.pts[c], bt.pts[d])
				ids = ids[4:]
				if da > h.squaredLimit && db > h.squaredLimit && dc > h.squaredLimit && dd > h.squaredLimit {
					continue
				}
				h.considerSquared(da, a)
				h.considerSquared(db, b)
				h.considerSquared(dc, c)
				h.considerSquared(dd, d)
			}
			for _, i := range ids {
				h.considerSquared(bt.distSq(query, bt.pts[i]), i)
			}
			return
		}
		for _, i := range ids {
			h.consider(neighbour{dist: bt.distSq(query, bt.pts[i]), idx: i})
		}
		return
	}
	// Visit the child whose centroid is nearer first, tightening the bound
	// sooner and so pruning the far child more often. distSq orders identically.
	dl := bt.distSq(query, n.left.centroid)
	dr := bt.distSq(query, n.right.centroid)
	if dl <= dr {
		bt.searchKNN(n.left, query, h, dl)
		bt.searchKNN(n.right, query, h, dr)
	} else {
		bt.searchKNN(n.right, query, h, dr)
		bt.searchKNN(n.left, query, h, dl)
	}
}

// knnHeap keeps the k best neighbours seen so far as a binary max-heap keyed by
// (dist, idx): the root is the current worst member, so it is what a new
// candidate must beat and what bounds the search. Ordering by (dist, idx)
// reproduces the brute-force tie-break (nearest ties → lowest training index).
type knnHeap struct {
	k            int
	items        []neighbour
	squaredLimit float64
}

func (h *knnHeap) full() bool     { return len(h.items) >= h.k }
func (h *knnHeap) worst() float64 { return h.items[0].dist }

func compareNeighbors(a, b neighbour) int {
	if a.dist != b.dist {
		return cmp.Compare(a.dist, b.dist)
	}
	return cmp.Compare(a.idx, b.idx)
}

// worseThan reports whether a ranks strictly after b under (dist, idx) order —
// i.e. a is a "larger" (worse) neighbour than b.
func worseThan(a, b neighbour) bool {
	if a.dist != b.dist {
		return a.dist > b.dist
	}
	return a.idx > b.idx
}

// Two distinct squared distances can round to the same Euclidean distance.
// Rank candidates by their rounded roots. The square of the next larger
// representable root lets us reject distant candidates before taking a root.
func (h *knnHeap) considerSquared(sq float64, idx int) {
	if sq > h.squaredLimit {
		return
	}
	if h.consider(neighbour{math.Sqrt(sq), idx}) && h.full() {
		next := math.Nextafter(h.worst(), math.Inf(1))
		h.squaredLimit = next * next
	}
}

func (h *knnHeap) consider(c neighbour) bool {
	if len(h.items) < h.k {
		h.items = append(h.items, c)
		h.up(len(h.items) - 1)
		return true
	}
	if worseThan(h.items[0], c) { // c is better than the current worst
		h.items[0] = c
		h.down(0)
		return true
	}
	return false
}

func (h *knnHeap) up(i int) {
	for i > 0 {
		parent := (i - 1) / 2
		if !worseThan(h.items[i], h.items[parent]) {
			break
		}
		h.items[i], h.items[parent] = h.items[parent], h.items[i]
		i = parent
	}
}

func (h *knnHeap) down(i int) {
	n := len(h.items)
	for {
		l, r, largest := 2*i+1, 2*i+2, i
		if l < n && worseThan(h.items[l], h.items[largest]) {
			largest = l
		}
		if r < n && worseThan(h.items[r], h.items[largest]) {
			largest = r
		}
		if largest == i {
			break
		}
		h.items[i], h.items[largest] = h.items[largest], h.items[i]
		i = largest
	}
}

// --- radius / eps-neighbourhood ----------------------------------------------

// radius appends the indices of every point within eps of query to dst and
// returns the extended slice, in ascending index order. For L2 the membership
// test compares squared distances to eps² exactly as the brute-force DBSCAN
// scan does (avoiding a square root); for L1 it compares the summed absolute
// differences to eps. Pruning uses the true metric distance to the ball, so the
// returned set is bit-identical to the brute-force neighbourhood.
func (bt *ballTree) radius(query []float64, eps float64, dst []int) []int {
	dst = dst[:0]
	dst = bt.searchRadius(bt.root, query, eps, eps*eps, dst)
	sort.Ints(dst)
	return dst
}

func (bt *ballTree) searchRadius(n *ballNode, query []float64, eps, eps2 float64, dst []int) []int {
	if n == nil {
		return dst
	}
	// Prune when the ball's nearest possible point is already beyond eps.
	minDist := bt.dist(query, n.centroid) - n.radius
	if minDist > eps*(1+pruneSlack)+pruneSlack {
		return dst
	}
	if n.idx != nil { // leaf: test every point with DBSCAN's exact predicate
		for _, i := range n.idx {
			if bt.within(query, bt.pts[i], eps, eps2) {
				dst = append(dst, i)
			}
		}
		return dst
	}
	dst = bt.searchRadius(n.left, query, eps, eps2, dst)
	dst = bt.searchRadius(n.right, query, eps, eps2, dst)
	return dst
}

// within reports whether b lies within eps of a, using the same comparison the
// brute-force DBSCAN scan uses: squared distance ≤ eps² for L2, |·| sum ≤ eps
// for L1.
func (bt *ballTree) within(a, b []float64, eps, eps2 float64) bool {
	// Early-exit: the accumulator is monotonically non-decreasing (each term is ≥0),
	// so once it exceeds the threshold the point is out and the remaining dimensions
	// can only push it further out. Bailing returns the SAME boolean the full sum
	// would (a point that is within never trips the check, since its full sum ≤ thr),
	// so the neighbour set is bit-identical to the brute-force scan — it just skips
	// the tail dims of the far points that dominate a leaf test.
	switch bt.metric {
	case ballL1:
		var s float64
		for i := range a {
			s += math.Abs(a[i] - b[i])
			//perfscan:ignore PS3008 small-d early-exit predicate, classic-ML; SIMD breaks early-exit
			if s > eps {
				return false
			}
		}
		return true
	default: // ballL2
		var s float64
		for i := range a {
			d := a[i] - b[i]
			s += d * d
			//perfscan:ignore PS3008 small-d early-exit predicate, classic-ML query
			if s > eps2 {
				return false
			}
		}
		return true
	}
}
