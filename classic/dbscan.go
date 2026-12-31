package classic

import (
	"cmp"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
)

// DBSCANMetric selects the distance function DBSCAN uses to decide whether two
// samples lie within eps of each other.
type DBSCANMetric int

const (
	// DBSCANEuclidean is the straight-line (L2) distance ‖x−y‖₂ — the default,
	// matching scikit-learn's default metric.
	DBSCANEuclidean DBSCANMetric = iota
	// DBSCANManhattan is the city-block (L1) distance Σ|xᵢ−yᵢ|.
	DBSCANManhattan
)

// String renders the metric using scikit-learn's names ("euclidean",
// "manhattan").
func (m DBSCANMetric) String() string {
	switch m {
	case DBSCANEuclidean:
		return "euclidean"
	case DBSCANManhattan:
		return "manhattan"
	default:
		return fmt.Sprintf("DBSCANMetric(%d)", int(m))
	}
}

// DBSCANLabelNoise is the label assigned to points that belong to no cluster
// (density-unreachable "noise" points), matching scikit-learn's −1 convention.
const DBSCANLabelNoise = -1

// DBSCANOption configures a [DBSCAN] run. Options are prefixed WithDBSCAN* to
// keep the estimator's configuration namespace distinct from the other classic
// models.
type DBSCANOption func(*dbscanConfig)

type dbscanConfig struct {
	eps        float64      // neighborhood radius
	minSamples int          // core-point neighbor threshold (self included)
	metric     DBSCANMetric // distance function
}

func defaultDBSCANConfig() dbscanConfig {
	return dbscanConfig{eps: 0.5, minSamples: 5, metric: DBSCANEuclidean}
}

// ballMetricOfDBSCAN maps a DBSCANMetric onto the ball tree's metric enum.
func ballMetricOfDBSCAN(m DBSCANMetric) ballMetric {
	if m == DBSCANManhattan {
		return ballL1
	}
	return ballL2
}

// WithDBSCANEps sets the neighborhood radius eps (default 0.5): two samples are
// neighbors when their distance is ≤ eps. It is the most important knob — larger
// eps merges points into fewer, bigger clusters. eps must be > 0.
func WithDBSCANEps(eps float64) DBSCANOption { return func(c *dbscanConfig) { c.eps = eps } }

// WithDBSCANMinSamples sets the minimum neighborhood size (the point itself
// included) for a sample to be a core point (default 5, matching sklearn).
// Larger values demand denser regions and label more points as noise.
// minSamples must be ≥ 1.
func WithDBSCANMinSamples(n int) DBSCANOption { return func(c *dbscanConfig) { c.minSamples = n } }

// WithDBSCANMetric selects the distance metric (default [DBSCANEuclidean]).
func WithDBSCANMetric(m DBSCANMetric) DBSCANOption { return func(c *dbscanConfig) { c.metric = m } }

// DBSCAN is Density-Based Spatial Clustering of Applications with Noise (Ester,
// Kriegel, Sander & Xu, "A Density-Based Algorithm for Discovering Clusters in
// Large Spatial Databases with Noise", KDD 1996). It groups points that are
// packed closely together and marks points in low-density regions as noise,
// discovering the number of clusters on its own — no K is required.
//
// Two hyper-parameters define density: a radius eps and a count minSamples. A
// point is a *core point* when at least minSamples points (itself included) lie
// within eps of it. Clusters are the connected components of the core points
// under eps-reachability; a non-core point within eps of a core point is a
// *border point* and joins that core's cluster; everything else is *noise*
// (label [DBSCANLabelNoise]).
//
// # For AI practitioners
//
// DBSCAN is the go-to when clusters are non-convex or of unequal size and you
// don't know how many there are — cases where [KMeans] and [GaussianMixture]
// (which assume roughly blob-shaped clusters and a fixed K) struggle. It also
// isolates outliers as noise. Construct with [NewDBSCAN] and WithDBSCAN*
// options, then call [DBSCAN.Fit] to get integer labels (contiguous 0,1,2,… for
// clusters, −1 for noise) and [DBSCAN.CoreSampleIndices] for the core points.
// The result is deterministic given (eps, minSamples, metric, point order),
// matching scikit-learn's labels up to a renumbering of cluster ids. Cost is
// O(n log n) in one dimension and up to O(n²) with the ball tree. A common
// heuristic sets minSamples ≥ d+1 for d-dimensional data.
//
// # For everyone else
//
// DBSCAN finds clusters by looking for crowds: wherever many points sit close
// together it grows a cluster outward through the crowd, and points stranded in
// sparse space are called noise instead of being forced into a group. Unlike
// methods that need you to say "make 3 clusters", it figures out how many
// crowds there are, and it happily finds long, curvy clusters — not just round
// blobs.
type DBSCAN struct {
	cfg dbscanConfig

	labels []int  // per-sample cluster id (−1 = noise)
	core   []bool // per-sample core-point flag
	fitted bool
}

// NewDBSCAN constructs an unfitted DBSCAN estimator with the given options
// (defaults: eps=0.5, minSamples=5, euclidean metric).
func NewDBSCAN(opts ...DBSCANOption) *DBSCAN {
	cfg := defaultDBSCANConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &DBSCAN{cfg: cfg}
}

// dbscanSlabBlock is how many ints a core-neighbourhood slab block holds. One allocation per block
// replaces one per core point; a list longer than this gets its own exact-sized block.
const dbscanSlabBlock = 4096

// Fit clusters X[n][d] and returns per-sample labels: contiguous cluster ids
// 0,1,2,… assigned in order of discovery, and [DBSCANLabelNoise] (−1) for noise
// points. The returned slice aliases the estimator's internal state; the same
// labels are available afterwards via [DBSCAN.Labels]. Fit errors on empty or
// ragged input, eps ≤ 0, or minSamples < 1.
func (m *DBSCAN) Fit(x [][]float64) ([]int, error) {
	n := len(x)
	if n == 0 {
		return nil, fmt.Errorf("classic: dbscan needs at least one sample")
	}
	if m.cfg.eps <= 0 {
		return nil, fmt.Errorf("classic: dbscan eps must be > 0, got %g", m.cfg.eps)
	}
	if m.cfg.minSamples < 1 {
		return nil, fmt.Errorf("classic: dbscan minSamples must be ≥ 1, got %d", m.cfg.minSamples)
	}
	d := len(x[0])
	for _, row := range x {
		if len(row) != d {
			return nil, fmt.Errorf("classic: dbscan ragged X")
		}
	}

	m.core = make([]bool, n)
	labels := make([]int, n)
	if m.cfg.minSamples <= n && n >= 64 && m.coversBox(x) {
		// All labels are already zero.
		for i := range m.core {
			m.core[i] = true
		}
	} else {
		for i := range labels {
			labels[i] = DBSCANLabelNoise
		}
		if m.cfg.minSamples <= n && !(n >= 64 && d == 1 && m.fitLine(x, labels)) {
			m.fitNeighborhoods(x, labels)
		}
	}
	m.labels, m.fitted = labels, true
	return labels, nil
}

// The diagonal bounds every pair under either metric. Stop as soon as the
// growing box is too wide, so sparse data usually needs only a few rows.
func (m *DBSCAN) coversBox(x [][]float64) bool {
	eps2 := m.cfg.eps * m.cfg.eps
	// A ball with diameter below eps also certifies all pairs. Keep
	// ample rounding slack for the two sums and avoid extreme scales.
	if m.cfg.metric == DBSCANEuclidean && len(x[0]) <= 4096 && eps2 >= 0x1p-960 && eps2 <= 0x1p960 {
		covered := true
		for _, row := range x[1:] {
			sq := squaredEuclidean(x[0], row)
			if sq > eps2 {
				return false
			}
			if !(sq <= eps2*0.249999) {
				covered = false
				break
			}
		}
		if covered {
			return true
		}
	}
	lo, hi := slices.Clone(x[0]), slices.Clone(x[0])
	for _, row := range x {
		for j, v := range row {
			lo[j], hi[j] = min(lo[j], v), max(hi[j], v)
		}
		if !m.dist(lo, hi, eps2) {
			return false
		}
	}
	return true
}

// On a line the neighborhood is a contiguous window with monotone ends.
// Use the original distance predicate even at rounded or subnormal boundaries.
func (m *DBSCAN) fitLine(x [][]float64, labels []int) bool {
	if math.IsNaN(m.cfg.eps) {
		return false
	}
	order := make([]int, len(x))
	for i, row := range x {
		if math.IsNaN(row[0]) || math.IsInf(row[0], 0) {
			return false
		}
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int { return cmp.Compare(x[i][0], x[j][0]) })
	eps2 := m.cfg.eps * m.cfg.eps
	near := func(i, j int) bool { return m.dist(x[i], x[j], eps2) }
	lo, hi, prev, groups := 0, 0, -1, 0
	for _, i := range order {
		for !near(i, order[lo]) {
			lo++
		}
		for hi < len(order) && near(i, order[hi]) {
			hi++
		}
		if hi-lo < m.cfg.minSamples {
			continue
		}
		m.core[i] = true
		if prev < 0 || !near(i, prev) {
			groups++
		}
		labels[i] = groups - 1
		prev = i
	}
	// Number components by first core in INPUT order, as in the flood fill.
	ids := make([]int, groups)
	next := 0
	for i, g := range labels {
		if g < 0 {
			continue
		}
		if ids[g] == 0 {
			next++
			ids[g] = next
		}
		labels[i] = ids[g] - 1
	}
	// All reachable cores on one side of a border point are connected.
	// Only the nearest on each side matters. The earlier component wins.
	for range 2 {
		prev = -1
		for _, i := range order {
			if m.core[i] {
				prev = i
				continue
			}
			if prev >= 0 && near(i, prev) && (labels[i] < 0 || labels[prev] < labels[i]) {
				labels[i] = labels[prev]
			}
		}
		slices.Reverse(order)
	}
	return true
}

type radiusSearch func(i int, masks []uint64, dst []int) []int

func (m *DBSCAN) fitNeighborhoods(x [][]float64, labels []int) {
	n := len(x)
	eps2 := m.cfg.eps * m.cfg.eps
	d := len(x[0])
	if d >= 32 && m.fitBinary(x, labels, eps2) {
		return
	}
	if n >= 256 && d == 2 {
		if grid := newPlaneGrid(x, m.cfg.eps); grid != nil {
			grid.fit(x, m, labels, eps2)
			return
		}
	}
	// Keep packed adjacency for moderately sized, high-dimensional
	// data. Otherwise check for dense neighborhoods before encoding.
	var packed *packedKNN
	var manhattan radiusSearch
	canPack := m.cfg.metric == DBSCANEuclidean && eps2 > 0 && !math.IsInf(eps2, 1)
	if canPack && d >= 16 && n <= 8192 {
		packed = newPackedIndex(x)
		if packed != nil && m.packedDense(packed, labels, eps2) {
			return
		}
	}
	if packed == nil && n >= 256 {
		if m.denseSample(x, eps2) {
			m.fitTree(nil, x, labels, eps2)
			return
		}
		if canPack && (d < 16 || n > 8192) {
			packed = newPackedIndex(x)
		} else if m.cfg.metric == DBSCANManhattan && n <= 65536 {
			manhattan = newManhattanRadius(x, m.cfg.eps)
		}
	}
	var tree *ballTree
	if packed == nil && manhattan == nil {
		tree = buildBallTree(x, ballMetricOfDBSCAN(m.cfg.metric))
	}
	var overflow atomic.Bool
	neighbors := make([][]int, n)
	// The indexes are immutable. Each worker owns a band of output rows.
	ng := runtime.GOMAXPROCS(0)
	if ng > n {
		ng = n
	}
	neigh := func(lo, hi int) {
		var buf []int
		var masks []uint64
		if packed != nil || manhattan != nil {
			masks = make([]uint64, (n+knnTile-1)/knnTile)
		}
		// Core neighbourhoods are carved from a per-goroutine SLAB rather than allocated one at a
		// time. Every core list is retained in neighbors for the whole of Fit and dropped together
		// when it returns — neighbors is a local, never returned and never stored on the receiver
		// — so their lifetimes are identical and a shared block pins nothing beyond its own
		// members (FOLD-ONLY-OBJECTS-WITH-IDENTICAL-LIFETIMES-001). The slab is per goroutine for
		// the same reason buf is: a block shared across goroutines would be raced on.
		//
		// Each list is cut with a three-index slice so its capacity stops at its own end; without
		// that cap an append by a future reader would overwrite the next list in the block.
		var slab []int
		// A sample can miss a dense region. Bound retained indices per
		// band and restart with the streaming tree before expansion.
		budget := int64(hi-lo) * 256
		//perfscan:ignore PS2004 one-time Fit; escaping neighbor slice, resource-only
		for i := lo; i < hi; i++ {
			if packed != nil {
				buf, _ = packed.radiusCandidates(x[i], m.cfg.eps, eps2, masks, buf[:0], 0)
			} else if manhattan != nil {
				buf = manhattan(i, masks, buf[:0])
			} else if tree != nil {
				buf = tree.searchRadius(tree.root, x[i], m.cfg.eps, eps2, buf[:0])
			} else {
				buf = buf[:0]
				for j := range n {
					if m.dist(x[i], x[j], eps2) {
						buf = append(buf, j)
					}
				}
			}
			core := len(buf) >= m.cfg.minSamples
			//perfscan:ignore PS6024 receiver output not scratch; one-time fit false positive
			m.core[i] = core
			// Only CORE neighbourhoods are ever read: the flood fill below dereferences
			// neighbors[cur] solely under `if m.core[cur]`, and nothing else in the file
			// touches the slice. Retaining a non-core list allocates a result no code
			// path will read, so it is skipped — which also means Fit holds only the core
			// lists after it returns instead of all n.
			if core {
				budget -= int64(len(buf))
				if budget < 0 {
					overflow.Store(true)
					return
				}
				if len(buf) > cap(slab)-len(slab) {
					// A fresh block. Earlier lists keep pointing at the previous one, which stays
					// alive exactly as long as they do.
					sz := dbscanSlabBlock
					if len(buf) > sz {
						sz = len(buf)
					}
					slab = make([]int, 0, sz)
				}
				off := len(slab)
				slab = append(slab, buf...) // capacity is guaranteed above, so this cannot move
				neighbors[i] = slab[off:len(slab):len(slab)]
			}
		}
	}
	if ng <= 1 {
		neigh(0, n)
	} else {
		var wg sync.WaitGroup
		//perfscan:ignore PS3011 one-time fit already parallel; static-vs-dynamic chunk marginal
		chunk := (n + ng - 1) / ng
		for lo := 0; lo < n; lo += chunk {
			hi := lo + chunk
			if hi > n {
				hi = n
			}
			wg.Add(1)
			go func(lo, hi int) {
				defer wg.Done()
				neigh(lo, hi)
			}(lo, hi)
		}
		wg.Wait()
	}

	if overflow.Load() {
		m.fitTree(tree, x, labels, eps2)
		return
	}

	// Seed order alone determines border ownership. Mark on discovery so
	// each core is queued at most once, regardless of neighborhood order.
	label := 0
	var stack []int
	for i := range n {
		if labels[i] != DBSCANLabelNoise || !m.core[i] {
			continue
		}
		labels[i] = label
		stack = append(stack, i)
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for _, j := range neighbors[cur] {
				if labels[j] != DBSCANLabelNoise {
					continue
				}
				labels[j] = label
				if m.core[j] {
					stack = append(stack, j)
				}
			}
		}
		label++
	}
}

// dist reports whether the distance between a and b is within eps, i.e. ≤ eps
// (comparing against eps² for the euclidean metric to avoid a square root).
func (m *DBSCAN) dist(a, b []float64, eps2 float64) bool {
	switch m.cfg.metric {
	case DBSCANManhattan:
		var s float64
		//perfscan:ignore PS3010 low-trip dim reduction; one-time fit
		for i := range a {
			s += math.Abs(a[i] - b[i])
		}
		return s <= m.cfg.eps
	default: // euclidean
		var s float64
		for i := range a {
			dv := a[i] - b[i]
			s += dv * dv
		}
		return s <= eps2
	}
}

// Labels returns the fitted per-sample cluster labels (−1 = noise). It panics
// if called before [DBSCAN.Fit].
func (m *DBSCAN) Labels() []int {
	if !m.fitted {
		panic("classic: DBSCAN.Labels before Fit")
	}
	return m.labels
}

// CoreSampleIndices returns the indices of the core points (samples with at
// least minSamples neighbors within eps, themselves included), in ascending
// order — the analogue of scikit-learn's core_sample_indices_. It panics if
// called before [DBSCAN.Fit].
func (m *DBSCAN) CoreSampleIndices() []int {
	if !m.fitted {
		panic("classic: DBSCAN.CoreSampleIndices before Fit")
	}
	var out []int
	for i, c := range m.core {
		if c {
			out = append(out, i)
		}
	}
	return out
}

// NumClusters returns the number of clusters found (excluding noise). It panics
// if called before [DBSCAN.Fit].
func (m *DBSCAN) NumClusters() int {
	if !m.fitted {
		panic("classic: DBSCAN.NumClusters before Fit")
	}
	mx := -1
	for _, l := range m.labels {
		if l > mx {
			mx = l
		}
	}
	return mx + 1
}
