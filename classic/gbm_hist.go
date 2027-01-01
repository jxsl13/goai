package classic

import (
	"math"
	"runtime"
	"sort"

	"github.com/jxsl13/goai/internal/parallel"
)

// histRadixCutoff is the column length above which the per-feature quantile sort switches
// from sort.Float64s to the O(n) LSD radix (tree.go's proven transform). Below it the
// comparison sort's lower constant wins.
//
//perfscan:ignore PS6023 tuning const; coverage-gap not a throughput change
const histRadixCutoff = 512

// gbmHistSetupParWork gates the one-time parallel per-feature binning in newHistBuilder (n·d work).
//
//perfscan:ignore PS6023 tuning const; coverage-gap not a throughput change
const gbmHistSetupParWork = 1 << 16

// histBuilder is the histogram weak-learner grower for gradient boosting — the
// fast large-N path, opt-in via WithGBMHistogram. It bins every feature into
// nbins quantile bins ONCE (the order depends only on X, never on the per-round
// residual), then at each node accumulates the round's residual into per-bin
// gradient histograms and scans BIN BOUNDARIES for the best variance-reduction
// split. Node cost is O(m·d + d·bins) — the split scan reads ≤bins values per
// feature instead of the exact builder's O(d·m) sorted walk, and the histogram
// build streams the compact uint16 bin codes cache-resident where the exact
// path's per-node sorted-column reads thrash L3 past ~L3/N. Measured 5.85× on a
// 60k×20 fit at identical holdout accuracy.
//
// The chosen threshold is a bin edge (a data quantile), not the exact midpoint
// between adjacent distinct values, so the trees are NOT bit-identical to the
// exact gbmBuilder — but with 256 bins on continuous features the split set is a
// dense subset of the exact candidates and the boosted model matches within
// noise (that is precisely why histogram GBMs are the production default in
// LightGBM / sklearn HistGradientBoosting). It produces the same gbmTree shape,
// so prediction is unchanged. It shares leaf updates with gbmBuilder, so it
// is a drop-in for both the regressor and the classifier weak learners.
// histBin holds one histogram bin's gradient sum and sample count together. The
// scatter that fills the histogram (buildHist) and the sweep that reads it
// (buildNode) both touch a bin's sum AND count at the same index, so keeping them
// interleaved lands both in one cache line — half the line traffic of the old
// parallel []float64 / []int32 arrays. The final four bytes hold an immutable
// full-sample count in buffer zero, reusing the old alignment padding.
type histBin struct {
	sum       float64
	cnt       int32
	rootCount int32
}

type histBuilder struct {
	leafSums          []float64
	newton            bool
	y                 []float64 // current round's target (residual); set per round via grow
	n, d              int
	maxDepth, minLeaf int
	nbins             int
	edges             [][]float64 // [d][≤nbins-1] ascending split thresholds
	binned            []uint16    // [n*d] row-major bin codes, local until flattened
	hist              [][]histBin // [maxDepth][d*nbins] per-level (gradient sum, count) histograms
	idxbuf            []int       // reusable full-sample index scratch
	contrib           []float64   // [n] per-sample leaf value of the last grown tree (full-sample rounds)
	results           []histSplit
	flat              bool // codes include the feature offset
	canonical         bool // all rows in natural order
	wantContrib       bool // capture contrib this round (only when the round grows on all n samples)
}

// newHistBuilder bins every feature once and allocates the reusable scratch.
func newHistBuilder(x [][]float64, n, d, maxDepth, minLeaf, nbins int) *histBuilder {
	if nbins < 2 {
		nbins = 2
	}
	b := &histBuilder{n: n, d: d, maxDepth: maxDepth, minLeaf: minLeaf, nbins: nbins}

	b.edges = make([][]float64, d)
	b.binned = make([]uint16, n*d)
	discrete := make([]bool, d)
	// Keep row IDs during the radix sort. In sorted order the bin index
	// can only advance, so one walk replaces a binary search per sample.
	binFeatures := func(f0, f1 int) {
		var col []float64
		var keys, tmp []uint64
		var ids, work []int
		for f := f0; f < f1; f++ {
			if n >= 128 && b.binByteColumn(x, f) {
				discrete[f] = true
				continue
			}
			if col == nil {
				col = make([]float64, n)
				if n >= histRadixCutoff {
					keys, tmp = make([]uint64, n), make([]uint64, n)
					ids, work = make([]int, n), make([]int, n)
				}
			}
			for i, row := range x {
				col[i] = row[f]
			}
			if ids != nil {
				for i := range ids {
					ids[i] = i
				}
				gbmRadixByKey(ids, col, keys, tmp, work)
			} else {
				sort.Float64s(col)
			}
			edges := make([]float64, 0, nbins-1)
			for q := 1; q < nbins; q++ {
				pos := q * n / nbins
				if ids != nil {
					pos = ids[pos]
				}
				v := col[pos]
				if len(edges) == 0 || v > edges[len(edges)-1] {
					edges = append(edges, v)
				}
			}
			b.edges[f] = edges
			if ids == nil || math.IsNaN(edges[0]) {
				for i, row := range x {
					b.binned[i*d+f] = uint16(sort.SearchFloat64s(edges, row[f]))
				}
				continue
			}
			bin := 0
			for _, i := range ids {
				v := col[i]
				if math.IsNaN(v) {
					b.binned[i*d+f] = uint16(len(edges))
					continue
				}
				for bin < len(edges) && v > edges[bin] {
					bin++
				}
				b.binned[i*d+f] = uint16(bin)
			}
		}
	}
	// Each band needs one value column and four sorting buffers.
	// Limit that scratch to 32 MiB or one band for very large n.
	bands := min(runtime.GOMAXPROCS(0), d, max(1, n*d/(gbmHistSetupParWork/2)), max(1, (32<<20)/40/n))
	parallel.Rows(bands, func(lo, hi int) { binFeatures(lo*d/bands, hi*d/bands) })
	// Only populated ranges contribute to the scan work estimate.
	candidates := 0
	width := 2
	for f, edges := range b.edges {
		candidates += len(edges)
		if !discrete[f] {
			width = nbins
		}
		width = max(width, len(edges)+1)
	}
	b.nbins, nbins = width, width
	if workers := min(d, runtime.GOMAXPROCS(0), parallel.Workers(), candidates/8192); workers > 1 {
		b.results = make([]histSplit, workers)
	}
	// Internal nodes use full histograms. Terminal children only
	// need the sums of feature zero, shared across every leaf pair.
	b.hist = make([][]histBin, maxDepth)
	for l := range b.hist {
		b.hist[l] = make([]histBin, d*nbins)
	}
	b.leafSums = make([]float64, nbins)
	b.idxbuf = make([]int, n)
	b.contrib = make([]float64, n)
	return b
}

// leafNode makes a leaf and, on a full-sample round, records value as the tree's
// contribution for every sample reaching this leaf. The bin partition routes each
// training sample to the same leaf its float-threshold predict would (bin ≤ bestBin
// ⟺ x ≤ edges[bestBin]), so contrib[s] equals tree.root.predict(x[s]) exactly —
// letting the boosting loop skip the O(n·depth) retraversal (§C-gbm).
func (b *histBuilder) leafNode(idx []int, value float64) *gbmNode {
	if b.newton {
		value = gbmNewtonLeaf(b.y, idx)
	}
	if b.wantContrib {
		for _, s := range idx {
			b.contrib[s] = value
		}
	}
	return &gbmNode{leaf: true, value: value}
}

// lastContrib returns the per-sample leaf values captured while growing the most
// recent full-sample tree (see leafNode).
func (b *histBuilder) lastContrib() []float64 { return b.contrib }

// histBuildParWork gates the feature split in buildHist: fork only when the node's work —
// samples times features — is large enough to pay for it. Small nodes deep in a tree run serial.
//
//perfscan:ignore PS6023 tuning const; coverage-gap not a throughput change
const histBuildParWork = 1 << 17

// histMinFeatPerWorker is the floor on a worker's share of the feature range. Every worker walks
// the WHOLE sample list, so the per-sample cost of that walk (the row slice, the residual load)
// is paid once per worker rather than once in total. Giving a worker too few features makes that
// overhead the dominant term. Swept at d=20 with 12 cores, minimum of three runs on
// BenchmarkGBMHist_hist_80k: 1 feature 212.7 ms, 2 features 216.8, 4 features 209.7, 8 features
// 231.4. The floor matters at the TOP end — 8 leaves only two workers — and the 1-to-4 spread is
// inside the run-to-run noise, so 4 is chosen for the margin it keeps on machines with more cores.
//
//perfscan:ignore PS6023 tuning const; coverage-gap not a throughput change
const histMinFeatPerWorker = 4

// buildHist clears buffer `buf` and accumulates the round target over idx into it.
//
// Split over FEATURES, not over samples. Each feature owns a disjoint window h[f*nb:(f+1)*nb] and
// every sample contributes to exactly one bin of it, so a feature split gives each worker a
// private region while each bin still accumulates its samples in ascending idx order — the result
// is BIT-IDENTICAL. A sample-band split would need per-worker partial histograms merged
// afterwards, which reassociates every bin's sum and is not.
func (b *histBuilder) buildHist(idx []int, buf int) {
	if b.buildPairs(idx, buf) {
		return
	}
	d := b.d
	nw := 1
	if w := runtime.GOMAXPROCS(0); w > 1 && d >= 2*histMinFeatPerWorker && len(idx)*d >= histBuildParWork {
		nw = min(w, d/histMinFeatPerWorker)
	}
	if nw <= 1 {
		b.buildHistBand(idx, buf, 0, d)
		return
	}
	parallel.Rows(nw, func(lo, hi int) { b.buildHistBand(idx, buf, lo*d/nw, hi*d/nw) })
}

// buildHistBand clears and accumulates the histogram columns of features [f0,f1).
func (b *histBuilder) buildHistBand(idx []int, buf, f0, f1 int) {
	h, nb := b.hist[buf], b.nbins
	// Full rounds have identical root counts. Restore those counts
	// and stream the residuals directly without reading row indices.
	if buf == 0 && b.canonical {
		for j := f0 * nb; j < f1*nb; j++ {
			h[j].sum = 0
			h[j].cnt = h[j].rootCount
		}
		d := b.d
		for i, yi := range b.y[:b.n] {
			row := b.binned[i*d+f0 : i*d+f1]
			for _, bin := range row {
				h[bin].sum += yi
			}
		}
		return
	}
	for f := f0; f < f1; f++ {
		base := f * nb
		if buf == 0 && b.flat {
			for j := base; j <= base+len(b.edges[f]); j++ {
				h[j].sum = 0
				h[j].cnt = 0
			}
		} else {
			clear(h[base:][:len(b.edges[f])+1])
		}
	}
	// A flat index fits in the same uint16 as a local bin for
	// common feature counts. Each input row still contributes in order.
	y, binned, d := b.y, b.binned, b.d
	if b.flat {
		for _, i := range idx {
			yi := y[i]
			row := binned[i*d+f0 : i*d+f1]
			for ; len(row) >= 4; row = row[4:] {
				p, q, r, s := row[0], row[1], row[2], row[3]
				h[p].sum += yi
				h[q].sum += yi
				h[r].sum += yi
				h[s].sum += yi
				h[p].cnt++
				h[q].cnt++
				h[r].cnt++
				h[s].cnt++
			}
			for _, bin := range row {
				h[bin].sum += yi
				h[bin].cnt++
			}
		}
		return
	}
	for _, i := range idx {
		yi := y[i]
		row := binned[i*d+f0 : i*d+f1]
		base := f0 * nb
		for _, v := range row {
			bin := base + int(v)
			h[bin].sum += yi
			h[bin].cnt++
			base += nb
		}
	}
}

// subHist turns buffer `par` (the parent histogram) into the LARGER child's by
// subtracting the already-built smaller child in buffer `small` — the
// histogram-subtraction trick that builds only one child per node.
func (b *histBuilder) subHist(par, small, features int) {
	h, sh, nb := b.hist[par], b.hist[small], b.nbins
	for f := 0; f < features; f++ {
		base := f * nb
		n := len(b.edges[f]) + 1
		left, right := h[base:][:n], sh[base:][:n]
		for j := range left {
			left[j].sum -= right[j].sum
			left[j].cnt -= right[j].cnt
		}
	}
}

// grow sets the round target and grows one weak-learner tree over sample set idx.
func (b *histBuilder) grow(y []float64, idx []int) *gbmTree {
	// Convert the local codes once when the full histogram fits in
	// uint16. Feature zero keeps its original local bin numbers.
	if !b.flat && b.d <= (1<<16)/b.nbins {
		b.flat = true
		for i := range b.n {
			row := b.binned[i*b.d:][:b.d]
			for f := range row {
				row[f] += uint16(f * b.nbins)
				b.hist[0][row[f]].rootCount++
			}
		}
	}
	b.canonical = b.flat && len(idx) == b.n
	if b.canonical {
		for i, j := range idx {
			if i != j {
				b.canonical = false
				break
			}
		}
	}
	b.y = y
	b.wantContrib = len(idx) == b.n // full-sample round: every sample lands in a leaf, so contrib is complete
	work := b.idxbuf[:len(idx)]
	copy(work, idx) // partition works in place; never mutate the caller's idx
	b.buildHist(work, 0)
	return &gbmTree{root: b.buildNode(work, 0, 0)}
}

type histSplit struct {
	feature, bin, nl int
	gain             float64
}

func (b *histBuilder) bestSplit(h []histBin, m int, total float64) histSplit {
	workers := len(b.results)
	if workers < 2 {
		return b.scanFeatures(h, m, total, 0, b.d)
	}
	parallel.Rows(workers, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			b.results[j] = b.scanFeatures(h, m, total, j*b.d/workers, (j+1)*b.d/workers)
		}
	})
	// Reduce in feature order with a strict comparison so the first
	// feature and first threshold win ties, just as in the serial scan.
	best := b.results[0]
	for _, candidate := range b.results[1:] {
		if candidate.gain > best.gain {
			best = candidate
		}
	}
	return best
}

// For left count L, right count R, prefix S and total T, exact gain
// is D²/(m L R), where D = m S - L T. Screen only strict losers. The
// usual division-based calculation still decides every potential winner.
//
// The two formulas start from the same rounded S and T. Since m|S|
// <= |D| + m|T|, rounding the products, differences and means introduces
// error on the numerator scale bounded by a few dozen binary64 epsilons
// times |D| + m|T|. Allow 2^-42 m|T| for cancellation and shrink the
// squared comparison by 2^-40 for relative error. Restrict the limit
// so its product stays normal and finite even with 30-bit counts.
// Subnormal errors are negligible at that scale. Nonfinite gaps fail
// the strict test and fall through to the original calculation.
func (b *histBuilder) scanFeatures(h []histBin, m int, total float64, f0, f1 int) histSplit {
	nb := b.nbins
	bestGain := 0.0
	var limit float64
	slack := math.Abs(total) * float64(m) * 0x1p-42
	bestFeat, bestBin, bestNL := -1, -1, 0

	for f := f0; f < f1; f++ {
		base := f * nb
		var leftSum float64
		var nl int
		ne := len(b.edges[f])
		for sb, bin := range h[base:][:ne] {
			leftSum += bin.sum
			nl += int(bin.cnt)
			nr := m - nl
			if nl < b.minLeaf || nr < b.minLeaf {
				continue
			}
			gap := math.Abs(leftSum*float64(m)-total*float64(nl)) + slack
			if gap*gap < limit*float64(nl)*float64(nr) {
				continue
			}
			meanL := leftSum / float64(nl)
			meanR := (total - leftSum) / float64(nr)
			diff := meanL - meanR
			gain := float64(nl) * float64(nr) / float64(m) * diff * diff
			if gain > bestGain {
				bestGain, bestFeat, bestBin, bestNL = gain, f, sb, nl
				limit = 0
				if m <= 1<<30 && gain >= 0x1p-900 && gain <= 0x1p900 {
					limit = gain * float64(m) * (1 - 0x1p-40)
				}
			}
		}
	}
	return histSplit{bestFeat, bestBin, bestNL, bestGain}
}

// buildNode grows the subtree over idx whose histogram is ALREADY in buffer buf
// (built by the caller — the root by grow, each child by buildHist/subHist).
func (b *histBuilder) buildNode(idx []int, depth, buf int) *gbmNode {
	m := len(idx)
	h := b.hist[buf]
	var total float64 // = Σ residual over idx = sum of feature-0's histogram bins
	//perfscan:ignore PS3010 O(nbins) per-node partial sum, ~1/d of split loop, tiny share
	for j := 0; j <= len(b.edges[0]); j++ {
		total += h[j].sum
	}
	value := total / float64(m)
	if depth >= b.maxDepth || m < 2*b.minLeaf {
		return b.leafNode(idx, value)
	}
	split := b.bestSplit(h, m, total)
	bestFeat, bestBin, bestNL := split.feature, split.bin, split.nl
	if bestFeat < 0 {
		return b.leafNode(idx, value)
	}
	// Partition idx in place (unstable): bin ≤ bestBin goes left. nl==bestNL.
	cut := bestBin
	if b.flat {
		cut += bestFeat * b.nbins
	}
	lo := 0
	for k, s := range idx {
		bin := int(b.binned[s*b.d+bestFeat])
		// Keep the original in-place swap order. A right-hand row
		// swaps with itself and leaves the left count unchanged.
		right := (cut - bin) >> 63
		to := (lo &^ right) | (k & right)
		idx[to], idx[k] = s, idx[to]
		lo += 1 + right
	}
	left, right := idx[:lo], idx[lo:]
	// Build the SMALLER child's histogram into buf+1, then subtract from this
	// node's histogram (buf) in place to get the LARGER child's — one build per
	// node instead of two. Always recurse the buf+1 child FIRST: its subtree
	// reuses buffers ≥buf+1, so the larger child's histogram in buf survives.
	nl, nr := bestNL, m-bestNL
	node := &gbmNode{feature: bestFeat, threshold: b.edges[bestFeat][bestBin]}
	small := left
	if nr < nl {
		small = right
	}
	// Leaves use only feature zero's bin totals, in the same order as
	// an internal node. Preserve subtraction for the larger child so
	// the floating-point operations producing both means are unchanged.
	if depth+1 == b.maxDepth || max(nl, nr) < 2*b.minLeaf {
		if b.newton {
			// Both Newton leaves use their sampled residuals directly.
			node.left = b.leafNode(left, 0)
			node.right = b.leafNode(right, 0)
			return node
		}
		sums := b.leafSums[:len(b.edges[0])+1]
		clear(sums)
		for _, id := range small {
			sums[b.binned[id*b.d]] += b.y[id]
		}
		var leftTotal, rightTotal float64
		for j, v := range sums {
			leftTotal += v
			rightTotal += h[j].sum - v
		}
		if nr < nl {
			leftTotal, rightTotal = rightTotal, leftTotal
		}
		node.left = b.leafNode(left, leftTotal/float64(nl))
		node.right = b.leafNode(right, rightTotal/float64(nr))
		return node
	}
	b.buildHist(small, buf+1)
	b.subHist(buf, buf+1, b.d)
	if nl <= nr {
		node.left = b.buildNode(left, depth+1, buf+1)
		node.right = b.buildNode(right, depth+1, buf)
	} else {
		node.right = b.buildNode(right, depth+1, buf+1)
		node.left = b.buildNode(left, depth+1, buf)
	}
	return node
}

// gbmGrower is the weak-learner grower shared by the exact (gbmBuilder) and
// histogram (histBuilder) boosting paths — grow sets the round target and
// returns one tree over the sample set idx.
type gbmGrower interface {
	grow(y []float64, idx []int) *gbmTree
	// Only valid when grow received the complete training set.
	lastContrib() []float64
}

// grow adapts the exact builder to gbmGrower.
func (b *gbmBuilder) grow(y []float64, idx []int) *gbmTree { b.y = y; return b.fit(idx) }

// newGBMGrower builds the histogram grower when cfg enables it, else the exact one.
func newGBMGrower(c gbmConfig, x [][]float64, n, d int) gbmGrower {
	if c.histBins > 0 {
		if n >= histRadixCutoff && n <= 1<<24 && d >= 64 && d <= binaryMaxFeatures &&
			c.histBins >= 32 && c.histBins <= 1024 && n <= math.MaxInt/max(d, c.histBins) &&
			c.maxDepth <= 8 && probeHistogramValues(x) {
			if csr := compressSparseRows(x); csr != nil {
				b := newSparseHistogram(c, x, *csr)
				releaseCompressedRows(csr)
				return b
			}
		}
		b := newHistBuilder(x, n, d, c.maxDepth, c.minSamplesLeaf, c.histBins)
		b.newton = c.newton
		return b
	}
	if b := newPairGrower(c, x, n, d); b != nil {
		return b
	}
	if b := newOrdinalGrower(c, x, n, d); b != nil {
		return b
	}
	if n >= gbmRadixCutoff && n <= 1<<24 && d >= 64 && d <= binaryMaxFeatures {
		if csr := compressSparseRows(x); csr != nil {
			b := newSparseBoost(c, x, *csr)
			releaseCompressedRows(csr)
			return b
		}
	}
	b := newGBMBuilder(x, n, d, c.maxDepth, c.minSamplesLeaf)
	b.newton = c.newton
	return b
}
