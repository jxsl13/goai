package classic

import (
	"math"
	"sort"
)

// A zero value can share its quantile bin with other values. Store
// exceptions to this default bin, including their packed bin offsets.
type histException struct{ bin, zero int }

// Keep the existing two-bin kernel for apparent binary matrices.
// The probe can only reject an optimization. Compression still checks
// row occupancy, finite values and magnitudes on the entire input.
func probeHistogramValues(x [][]float64) bool {
	for i := range 8 {
		for _, v := range x[i*len(x)/8] {
			if v != 0 && v != 1 {
				return true
			}
		}
	}
	return false
}

type sparseHistColumn struct {
	feature     int
	start, zero int
	exceptions  []int
	codes       []int
}

// The default bin count follows from the node size. Recover its sum
// lazily for competitive columns, using the original sequence of
// small-child reductions and parent-minus-child subtractions.
type histFrame struct {
	pos    []int
	values []float64
	sums   []float64
	ready  []bool
}

type sparseHistogram struct {
	*histBuilder
	x          [][]float64
	side       []bool
	cols       []sparseHistColumn
	first, ptr []int
	entries    []histException
	frames     []histFrame
	bounds     []float64
	slack      float64
}

func newSparseHistogram(cfg gbmConfig, x [][]float64, csr CSR) *sparseHistogram {
	n, d := len(csr.RowPtr)-1, csr.Cols
	data := cartEntries(csr)
	// Preserve column zero for the node totals. Other empty features
	// have no valid cuts. Keep the original indices in the model.
	var features []int
	if x == nil && d > 4096 {
		features = []int{0}
		for _, e := range data {
			if f := int(e.feature); f != features[len(features)-1] {
				features = append(features, f)
			}
		}
		d = len(features)
	}
	// Above n bins every rank already occurs, including rank zero.
	nb := min(n+1, max(2, cfg.histBins))
	levels := min(n, cfg.maxDepth)
	b := &sparseHistogram{
		histBuilder: &histBuilder{
			n: n, d: d, nbins: nb, maxDepth: cfg.maxDepth, minLeaf: cfg.minSamplesLeaf, newton: cfg.newton,
			edges: make([][]float64, d), hist: make([][]histBin, levels+1),
			idxbuf: make([]int, n), contrib: make([]float64, n),
		},
		x: x, cols: make([]sparseHistColumn, d), first: make([]int, n), ptr: make([]int, n+1),
		frames: make([]histFrame, levels), bounds: make([]float64, d),
	}
	// Radix ordering puts negative zeros first in the omitted run.
	// Compression drops both signs, so count them before taking ranks.
	negZero := make([]int, d)
	for _, row := range x {
		for j, v := range row {
			if math.Float64bits(v) == 1<<63 {
				negZero[j]++
			}
		}
	}
	if x == nil {
		b.side = make([]bool, n)
		for f, ids := range csrNegativeZeros(csr) {
			j := int(f)
			if features != nil {
				var ok bool
				j, ok = sort.Find(len(features), func(i int) int { return int(f) - features[i] })
				if !ok {
					continue
				}
			}
			negZero[j] = len(ids)
		}
	}
	rows := make([]int, 0, len(data))
	bins := make([]int, 0, len(data))
	edgeCount := len(data) + d
	if d <= edgeCount/(nb-1) {
		edgeCount = d * (nb - 1)
	}
	edgeSpace := make([]float64, edgeCount)
	width := 0
	for f := range d {
		feature := f
		if features != nil {
			feature = features[f]
		}
		end := 0
		for end < len(data) && int(data[end].feature) == feature {
			end++
		}
		col := data[:end]
		data = data[end:]
		neg := 0
		for neg < len(col) && col[neg].value < 0 {
			neg++
		}
		missing := n - len(col)
		// Match binByteColumn's omission of the redundant maximum.
		discrete := n >= 128 && neg == 0 && negZero[f] == 0
		if discrete {
			for _, e := range col {
				if e.value > 255 || float64(uint8(e.value)) != e.value {
					discrete = false
					break
				}
			}
		}
		// The dense comparison sort can permute equal signed zeros.
		// Recover its chosen sign for small columns containing both.
		var tiny []float64
		if n < histRadixCutoff && negZero[f] > 0 && negZero[f] < missing {
			tiny = make([]float64, n)
			for i := range tiny {
				tiny[i] = csr.row(i).boostValue(feature)
			}
			sort.Float64s(tiny)
		}
		edges := edgeSpace[:0]
		for q := 1; q < nb; q++ {
			pos := int(int64(q) * int64(n) / int64(nb))
			v := 0.
			switch {
			case pos < neg:
				v = col[pos].value
			case pos >= neg+missing:
				v = col[pos-missing].value
			case tiny != nil:
				v = tiny[pos]
			case pos < neg+negZero[f]:
				v = math.Copysign(0, -1)
			}
			if discrete && (len(col) == 0 || v == col[len(col)-1].value) {
				break
			}
			if len(edges) == 0 || v > edges[len(edges)-1] {
				edges = append(edges, v)
			}
			if v == 0 {
				// Jump past all ranks in the implicit zero run.
				q = int((int64(neg+missing)*int64(nb) - 1) / int64(n))
			}
		}
		b.edges[f] = edges[:len(edges):len(edges)]
		edgeSpace = edgeSpace[len(edges):]
		zero := sort.SearchFloat64s(edges, 0)
		c := &b.cols[f]
		c.feature = feature
		c.start, c.zero = width, width+zero
		width += len(edges) + 1
		if f == 0 {
			for i := range b.first {
				b.first[i] = zero
			}
		}
		start := len(rows)
		bin := 0
		for _, e := range col {
			for bin < len(edges) && e.value > edges[bin] {
				bin++
			}
			if f == 0 {
				b.first[e.row] = bin
				continue
			}
			if bin != zero {
				rows = append(rows, int(e.row))
				bins = append(bins, c.start+bin)
				b.ptr[e.row+1]++
			}
		}
		c.exceptions = rows[start:len(rows):len(rows)]
		if x == nil {
			c.codes = bins[start:len(bins):len(bins)]
		}
	}
	for i := range n {
		b.ptr[i+1] += b.ptr[i]
	}
	b.entries = make([]histException, len(rows))
	// Transpose exception lists into packed row updates. The end
	// offsets become starts as each column consumes its slots.
	for _, c := range b.cols {
		for _, i := range c.exceptions {
			b.ptr[i+1]--
			b.entries[b.ptr[i+1]] = histException{bins[0], c.zero}
			bins = bins[1:]
		}
	}
	copy(b.ptr, b.ptr[1:])
	b.ptr[n] = len(rows)
	b.hist[0] = make([]histBin, width)
	return b
}

func (b *sparseHistogram) grow(y []float64, idx []int) *gbmTree {
	b.y = y
	b.wantContrib = len(idx) == b.n
	var peak float64
	for _, i := range idx {
		peak = max(peak, math.Abs(y[i]))
	}
	n := float64(len(idx))
	// At depth <=8 each bin combines at most nine ordered sums,
	// followed by a prefix or suffix scan. Across bins, each original
	// summand occurs at most once per level. Allow 1024 eps N² peak
	// for both reduction orders, subtraction and gain arithmetic.
	b.slack = n * n * max(peak, 1e-120) * 0x1p-42
	if !(peak < 1e120) || b.maxDepth > 8 || len(idx) > 1<<24 {
		b.slack = math.Inf(1)
	}
	work := b.idxbuf[:len(idx)]
	copy(work, idx)
	b.fill(work, 0, 0, false)
	return &gbmTree{root: b.node(work, 0, 0, 0)}
}

func (b *sparseHistogram) fill(idx []int, depth, buf int, terminal bool) {
	// Allocate only reached levels, including for very deep limits.
	width := len(b.hist[0])
	if terminal {
		width = len(b.edges[0]) + 1
	}
	b.hist[buf] = grownTo(b.hist[buf], width)
	h := b.hist[buf]
	if !terminal {
		frame := &b.frames[depth]
		if frame.pos == nil {
			frame.pos = make([]int, b.n)
			frame.sums = make([]float64, b.d)
			frame.ready = make([]bool, b.d)
		}
		clear(frame.pos)
		frame.values = grownTo(frame.values, len(idx))
		for h, i := range idx {
			frame.pos[i] = h + 1
			frame.values[h] = b.y[i]
		}
		clear(frame.ready)
	}
	clear(h)
	if !terminal {
		for _, c := range b.cols[1:] {
			h[c.zero].cnt = int32(len(idx))
		}
	}
	for _, i := range idx {
		v := b.y[i]
		first := &h[b.first[i]]
		first.sum += v
		first.cnt++
		if !terminal {
			for _, e := range b.entries[b.ptr[i]:b.ptr[i+1]] {
				h[e.bin].sum += v
				h[e.bin].cnt++
				h[e.zero].cnt--
			}
		}
	}
}

func (b *sparseHistogram) defaultSum(f, begin, depth int) float64 {
	var total float64
	// Removing exceptions from contiguous residuals preserves
	// the order of every nonzero addition, even in shuffled rounds.
	for j := begin; j <= depth; j++ {
		frame := &b.frames[j]
		if !frame.ready[f] {
			for _, i := range b.cols[f].exceptions {
				if p := frame.pos[i]; p != 0 {
					frame.values[p-1] = 0
				}
			}
			var sum float64
			for _, v := range frame.values {
				sum += v
			}
			for _, i := range b.cols[f].exceptions {
				if p := frame.pos[i]; p != 0 {
					frame.values[p-1] = b.y[i]
				}
			}
			frame.sums[f], frame.ready[f] = sum, true
		}
		if j == begin {
			total = frame.sums[f]
		} else {
			total -= frame.sums[f]
		}
	}
	return total
}

// Every cut has a side without the default bin. Bound n times the
// gain from that side using (n*sum-count*total)^2/(count*(n-count)).
// Replay the original left-to-right scan for all plausible winners.
func (b *sparseHistogram) split(h []histBin, n int, total float64, begin, depth int) histSplit {
	m := float64(n)
	slack := b.slack * m
	var limit float64
	for f, c := range b.cols {
		if math.IsInf(slack, 1) {
			b.bounds[f] = slack
			continue
		}
		bins := h[c.start:][:len(b.edges[f])+1]
		var num, raw float64
		denom := 1.
		for side := 0; side < 2; side++ {
			count := 0
			var sum float64
			for i := 0; i < len(bins); i++ {
				j := i
				if side == 1 {
					j = len(bins) - 1 - i
				}
				if c.start+j == c.zero {
					break
				}
				count += int(bins[j].cnt)
				sum += bins[j].sum
				if count < b.minLeaf || n-count < b.minLeaf {
					continue
				}
				delta := math.Abs(m*sum - total*float64(count))
				gap := delta + slack
				factor := float64(count) * float64(n-count)
				if gap*gap*denom > num*factor {
					num, raw, denom = gap*gap, delta, factor
				}
			}
		}
		b.bounds[f] = num / denom
		low := max(0., raw-slack)
		if v := low * low / denom; v >= 0x1p-900 && v <= 0x1p900 {
			limit = max(limit, v*(1-0x1p-40))
		}
	}
	best := histSplit{feature: -1}
	for f, c := range b.cols {
		if b.bounds[f] < limit || b.bounds[f] == 0 {
			continue
		}
		var sum float64
		nl := 0
		for j, bin := range h[c.start:][:len(b.edges[f])] {
			if f != 0 && j+c.start == c.zero {
				sum += b.defaultSum(f, begin, depth)
			} else {
				sum += bin.sum
			}
			nl += int(bin.cnt)
			if nl < b.minLeaf || n-nl < b.minLeaf {
				continue
			}
			l, r := float64(nl), float64(n-nl)
			diff := sum/l - (total-sum)/r
			gain := l * r / m * diff * diff
			if gain > best.gain {
				best = histSplit{f, j, nl, gain}
			}
		}
	}
	return best
}

func (b *sparseHistogram) node(idx []int, depth, buf, begin int) *gbmNode {
	h := b.hist[buf]
	var total float64
	for _, v := range h[:len(b.edges[0])+1] {
		total += v.sum
	}
	n := len(idx)
	if depth >= b.maxDepth || n < 2*b.minLeaf {
		return b.leafNode(idx, total/float64(n))
	}
	s := b.split(h, n, total, begin, depth)
	if s.feature < 0 {
		return b.leafNode(idx, total/float64(n))
	}
	node := &gbmNode{feature: b.cols[s.feature].feature, threshold: b.edges[s.feature][s.bin]}
	// The default bin decides all implicit zeros. Only the stored
	// exceptions can take the opposite branch.
	if b.x == nil {
		if s.feature == 0 {
			for _, i := range idx {
				b.side[i] = b.first[i] <= s.bin
			}
		} else {
			c := b.cols[s.feature]
			cut := c.start + s.bin
			for _, i := range idx {
				b.side[i] = c.zero <= cut
			}
			for h, i := range c.exceptions {
				b.side[i] = c.codes[h] <= cut
			}
		}
	}
	lo := 0
	for k, i := range idx {
		var left bool
		if b.x == nil {
			left = b.side[i]
		} else {
			left = b.x[i][node.feature] <= node.threshold
		}
		if left {
			idx[lo], idx[k] = i, idx[lo]
			lo++
		}
	}
	left, right := idx[:lo], idx[lo:]
	small := left
	if len(right) < lo {
		small = right
	}
	terminal := depth+1 == b.maxDepth || max(lo, n-lo) < 2*b.minLeaf
	if terminal && b.newton {
		node.left = b.leafNode(left, 0)
		node.right = b.leafNode(right, 0)
		return node
	}
	// Snapshot the smaller child's order before recursion mutates
	// its indices. Its histogram starts a fresh reduction chain. The
	// larger child inherits the parent's chain with one subtraction.
	b.fill(small, depth+1, buf+1, terminal)
	if terminal {
		h = h[:len(b.edges[0])+1]
	}
	child := b.hist[buf+1]
	for j := range h {
		h[j].sum -= child[j].sum
		h[j].cnt -= child[j].cnt
	}
	if lo <= n-lo {
		node.left = b.node(left, depth+1, buf+1, depth+1)
		node.right = b.node(right, depth+1, buf, begin)
	} else {
		node.right = b.node(right, depth+1, buf+1, depth+1)
		node.left = b.node(left, depth+1, buf, begin)
	}
	return node
}
