package classic

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR grows a regression tree on compressed sparse rows and finite
// targets. Missing entries are positive zero. Store negative zeros
// explicitly to preserve the feature ordering used by Fit.
func (m *DecisionTreeRegressor) FitCSR(x CSR, y []float64) error {
	n := len(y)
	if n == 0 || len(x.RowPtr)-1 != n || x.Cols < 1 || uint64(x.Cols) > math.MaxUint32 || uint64(n) > math.MaxUint32 {
		return fmt.Errorf("classic: invalid CSR regression tree dimensions")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	for _, v := range y {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("classic: nonfinite regression target")
		}
	}
	if len(x.Values)/n == x.Cols {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.Fit(rows, y)
	}
	b := cartBuilder{yf: y, regression: true, cfg: m.cfg}
	m.root = b.buildSparseRegression(x)
	m.nodes, m.levels = cartLayout(m.root, false)
	m.nFeature = x.Cols
	return nil
}

// PredictCSR predicts real values for compressed sparse queries.
func (m *DecisionTreeRegressor) PredictCSR(x CSR) ([]float64, error) {
	if m.root == nil || x.Cols != m.nFeature {
		return nil, fmt.Errorf("classic: regression tree needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	out := make([]float64, len(x.RowPtr)-1)
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = m.root.sparseLeaf(x.row(i)).value
		}
	}
	if cartSerial(len(out), m.levels-1) {
		work(0, len(out))
	} else {
		parallel.Rows(len(out), work)
	}
	return out, nil
}

// Skip automatic compression if target offsets are so large that
// the rounding allowance would force nearly every split to replay.
func screenRegressionTargets(y []float64) bool {
	lo, hi := y[0], y[0]
	for _, v := range y[1:] {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	span := hi - lo
	return regressionMargin(len(y), max(math.Abs(lo), math.Abs(hi))) < span*span
}

type regressionCandidate struct {
	col      []cartEntry
	estimate float64
}

type sparseRegressionTree struct {
	tiny       *CSR
	candidates []regressionCandidate
	*cartBuilder
	order    []cartEntry
	tmp      []cartEntry
	negative map[uint32][]int
	masked   []float64
}

func (b *cartBuilder) buildSparseRegression(x CSR) *cartNode {
	n := len(b.yf)
	data := orderedCartEntries(x)
	b.goLeft = make([]uint8, n)
	b.part = make([]int, n)
	r := sparseRegressionTree{cartBuilder: b, order: make([]cartEntry, n), tmp: make([]cartEntry, len(data))}
	if n < treeRadixCutoff {
		r.tiny = &x
	} else if b.x == nil {
		r.negative = csrNegativeZeros(x)
	}
	return r.grow(allIndices(n), data, 0)
}

// Reconstruct the full radix order only for the first column and
// competitive splits. Within the zero run, negative zeros come first.
func (r *sparseRegressionTree) ordered(idx []int, col []cartEntry, f uint32) []cartEntry {
	if r.tiny != nil {
		// Tiny dense fits comparison-sort each complete column once.
		// Filter that same root order, including ties, at child nodes.
		for i := range r.order {
			q := r.tiny.row(i)
			v := 0.
			if j, ok := slices.BinarySearch(q.cols, int(f)); ok {
				v = q.vals[j]
			}
			r.order[i] = cartEntry{row: uint32(i), value: v}
		}
		slices.SortFunc(r.order, func(a, b cartEntry) int { return cmp.Compare(a.value, b.value) })
		clear(r.goLeft)
		for _, i := range idx {
			r.goLeft[i] = 1
		}
		out := r.order[:0]
		for _, e := range r.order {
			if r.goLeft[e.row] != 0 {
				out = append(out, e)
			}
		}
		return out
	}
	out := r.order[:len(idx)]
	neg := 0
	for neg < len(col) && col[neg].value < 0 {
		neg++
	}
	copy(out, col[:neg])
	end := len(out) - (len(col) - neg)
	copy(out[end:], col[neg:])
	if neg == end {
		return out
	}
	for _, i := range idx {
		r.goLeft[i] = 0
	}
	for _, e := range col {
		r.goLeft[e.row] = 1
	}
	if r.x == nil {
		for _, i := range r.negative[f] {
			r.goLeft[i] = 2
		}
	}
	if r.x == nil && len(r.negative[f]) == 0 {
		p := neg
		for _, i := range idx {
			if r.goLeft[i] == 0 {
				out[p] = cartEntry{row: uint32(i)}
				p++
			}
		}
		return out
	}
	p, right := neg, 0
	for _, i := range idx {
		if r.goLeft[i] == 1 {
			continue
		}
		if r.goLeft[i] == 2 || r.x != nil && math.Signbit(r.x[i][f]) {
			out[p] = cartEntry{row: uint32(i), value: math.Copysign(0, -1)}
			p++
		} else {
			r.part[right] = i
			right++
		}
	}
	for h, i := range r.part[:right] {
		out[p+h] = cartEntry{row: uint32(i)}
	}
	return out
}

func (r *sparseRegressionTree) grow(idx []int, data []cartEntry, depth int) *cartNode {
	node := r.newNode()
	n := len(idx)
	first := 0
	for first < len(data) && data[first].feature == 0 {
		first++
	}
	order := r.ordered(idx, data[:first], 0)
	var sum, sq, peak float64
	for _, e := range order {
		v := r.yf[e.row]
		sum += v
		sq += v * v
		peak = max(peak, math.Abs(v))
	}
	node.value = sum / float64(n)
	var variance float64
	for _, e := range order {
		v := r.yf[e.row] - node.value
		variance += v * v
	}
	if r.stop(n, depth, variance/float64(n)) {
		return node
	}
	margin := regressionMargin(n, peak)
	// Compare estimates with twice the single-estimate allowance.
	// Replay the shortlist in feature order to preserve exact ties.
	limit := math.Inf(1)
	r.candidates = r.candidates[:0]
	best := cartSparseSplit{cost: math.Inf(1)}
	for rest := data; len(rest) > 0; {
		end := 1
		for end < len(rest) && rest[end].feature == rest[0].feature {
			end++
		}
		col := rest[:end]
		rest = rest[end:]
		if len(col) < r.cfg.minSamplesLeaf {
			continue
		}
		if !(margin < variance) {
			r.replaySplit(idx, col, &best)
			continue
		}
		estimate := r.estimate(col, n, sum, sq)
		if estimate > limit || math.IsInf(estimate, 1) {
			continue
		}
		limit = min(limit, estimate+2*margin)
		r.candidates = append(r.candidates, regressionCandidate{col, estimate})
	}
	for _, candidate := range r.candidates {
		if candidate.estimate > limit {
			continue
		}
		col := candidate.col
		r.replaySplit(idx, col, &best)
	}
	if best.col == nil {
		return node
	}
	node.leaf = false
	node.feature, node.threshold = int(best.col[0].feature), best.threshold
	// Keep row IDs in input order for each child's implicit zeros.
	var zeroLeft uint8
	if best.threshold >= 0 {
		zeroLeft = 1
	}
	for _, i := range idx {
		r.goLeft[i] = zeroLeft
	}
	for _, e := range best.col {
		r.goLeft[e.row] = 0
		if e.value <= best.threshold {
			r.goLeft[e.row] = 1
		}
	}
	mid, right := 0, 0
	for _, i := range idx {
		if r.goLeft[i] != 0 {
			idx[mid] = i
			mid++
		} else {
			r.part[right] = i
			right++
		}
	}
	copy(idx[mid:], r.part[:right])
	left, right := 0, 0
	for _, e := range data {
		if r.goLeft[e.row] != 0 {
			data[left] = e
			left++
		} else {
			r.tmp[right] = e
			right++
		}
	}
	copy(data[left:], r.tmp[:right])
	node.left = r.grow(idx[:mid], data[:left], depth+1)
	node.right = r.grow(idx[mid:], data[left:], depth+1)
	return node
}

// Any admissible cut has one side without implicit zeros. Accumulate
// only that side and screen using the same rounding bound as binary
// regression. The caller bounds target magnitudes before screening.
func (r *sparseRegressionTree) estimate(col []cartEntry, n int, sum, sq float64) float64 {
	best := math.Inf(1)
	minLeaf := max(1, r.cfg.minSamplesLeaf)
	for side := 0; side < 2; side++ {
		if side == 1 && len(col) == n {
			break
		}
		var s float64
		for i := 0; i < len(col) && i < n-minLeaf; i++ {
			h := i
			if side == 1 {
				h = len(col) - 1 - i
			}
			e := col[h]
			if len(col) < n && (e.value > 0) != (side == 1) {
				break
			}
			s += r.yf[e.row]
			p := i + 1
			if p < minLeaf {
				continue
			}
			var gap float64
			if side == 1 {
				gap = e.value
				if h > 0 && col[h-1].value > 0 {
					gap -= col[h-1].value
				}
			} else {
				gap = -e.value
				if h+1 < len(col) && (len(col) == n || col[h+1].value < 0) {
					gap += col[h+1].value
				}
			}
			if gap <= featureThreshold {
				continue
			}
			other := sum - s
			best = min(best, sq-s*s/float64(p)-other*other/float64(n-p))
		}
	}
	return best
}

func (r *sparseRegressionTree) exactSplit(order, col []cartEntry, best *cartSparseSplit) {
	var sum, sq, left, leftSq float64
	for _, e := range order {
		v := r.yf[e.row]
		sum += v
		sq += v * v
	}
	n, minLeaf := len(order), max(1, r.cfg.minSamplesLeaf)
	for p := 1; p <= n-minLeaf; p++ {
		a, z := order[p-1], order[p]
		v := r.yf[a.row]
		left += v
		leftSq += v * v
		if p < minLeaf || z.value-a.value <= featureThreshold {
			continue
		}
		costL := leftSq - left*left/float64(p)
		costR := (sq - leftSq) - (sum-left)*(sum-left)/float64(n-p)
		if cost := costL + costR; cost < best.cost {
			thr := (a.value + z.value) / 2
			if thr == z.value || math.IsInf(thr, 0) {
				thr = a.value
			}
			*best = cartSparseSplit{cost, thr, col, p}
		}
	}
}

func csrNegativeZeros(x CSR) map[uint32][]int {
	// Keep signed zeros in contiguous storage even for quantized
	// features with many explicit zeros. Ordinary CSR needs no table.
	var counts map[uint32]int
	total := 0
	for h, v := range x.Values {
		if v == 0 && math.Signbit(v) {
			if counts == nil {
				counts = make(map[uint32]int)
			}
			counts[uint32(x.ColInd[h])]++
			total++
		}
	}
	if total == 0 {
		return nil
	}
	negative := make(map[uint32][]int, len(counts))
	ids := make([]int, total)
	for f, n := range counts {
		negative[f] = ids[:0:n]
		ids = ids[n:]
	}
	for i := range len(x.RowPtr) - 1 {
		q := x.row(i)
		for h, v := range q.vals {
			if v == 0 && math.Signbit(v) {
				f := uint32(q.cols[h])
				negative[f] = append(negative[f], i)
			}
		}
	}
	return negative
}

func orderedCartEntries(x CSR) []cartEntry {
	data := cartEntries(x)
	// The dense radix sort is stable. Restore input order only within
	// equal nonzero runs, since classification can ignore that order.
	for i := 0; i < len(data); {
		j := i + 1
		for j < len(data) && data[j].feature == data[i].feature && data[j].value == data[i].value {
			j++
		}
		if j > i+1 {
			slices.SortFunc(data[i:j], func(a, b cartEntry) int { return cmp.Compare(a.row, b.row) })
		}
		i = j
	}
	return data
}

func (r *sparseRegressionTree) replaySplit(idx []int, col []cartEntry, best *cartSparseSplit) {
	f := col[0].feature
	if r.tiny == nil && len(idx) >= treeRadixCutoff && len(r.negative[f]) == 0 {
		split := 0
		for split < len(col) && col[split].value < 0 {
			split++
		}
		if r.orderedNonzero(idx, col, col, split, best) {
			return
		}
	}
	r.exactSplit(r.ordered(idx, col, f), col, best)
}
