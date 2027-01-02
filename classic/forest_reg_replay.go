package classic

import (
	"math"
	"slices"
)

func forestNegativeZero(x [][]float64) bool {
	for _, row := range x {
		for _, v := range row {
			if math.Float64bits(v) == 1<<63 {
				return true
			}
		}
	}
	return false
}

// A sorted column already orders distinct values. Copies of the
// same bootstrap row have identical targets, so they can be emitted
// consecutively. Ties across source rows require the stable sort.
func (r *sparseRegForest) replayColumn(idx []int, col []cartEntry, best *cartSparseSplit) bool {
	nz := r.replay.tmp[:0]
	split := 0
	for _, e := range col {
		w := r.counts[e.row]
		if w == 0 {
			continue
		}
		if len(nz) > 0 && nz[len(nz)-1].value == e.value {
			return false
		}
		for range w {
			nz = append(nz, e)
		}
		if e.value < 0 {
			split += w
		}
	}
	if len(nz) == 0 {
		return true
	}
	return r.replay.orderedNonzero(idx, nz, col, split, best)
}

// A standalone sparse tree also has the nonzero draws in stable
// order. Use the same prefix calculation for its exact candidates.
func (r *sparseRegressionTree) orderedNonzero(idx []int, nz, col []cartEntry, split int, best *cartSparseSplit) bool {
	zeros := len(idx) - len(nz)
	var sum, sq float64
	for _, e := range nz[:split] {
		v := r.yf[e.row]
		sum += v
		sq += v * v
	}
	if zeros > 0 {
		// Negative zero precedes positive zero in the radix order.
		// CSR columns with explicit negative zeros were excluded by
		// the caller. A compressed dense source may still contain them.
		if r.x != nil {
			f := col[0].feature
			for _, i := range idx {
				if math.Float64bits(r.x[i][f]) == 1<<63 {
					return false
				}
			}
		}
		// Suppress nonzero-feature draws in a private target copy.
		// Adding zero leaves the ordered sums unchanged. In particular
		// the repeated additions cannot be replaced by a count product.
		if r.masked == nil {
			r.masked = slices.Clone(r.yf)
		}
		for _, e := range nz {
			r.masked[e.row] = 0
		}
		for _, i := range idx {
			v := r.masked[i]
			sum += v
			sq += v * v
		}
		for _, e := range nz {
			r.masked[e.row] = r.yf[e.row]
		}
	}
	prefix, prefixSq := sum, sq
	for _, e := range nz[split:] {
		v := r.yf[e.row]
		sum += v
		sq += v * v
	}
	// No threshold can split the zero run. At its end restore the
	// exact prefix, including all zeros in the original draw order.
	n := len(idx)
	minLeaf := max(1, r.cfg.minSamplesLeaf)
	var left, leftSq float64
	cut := func(p int, a, b float64) {
		if p < minLeaf || n-p < minLeaf || b-a <= featureThreshold {
			return
		}
		costL := leftSq - left*left/float64(p)
		costR := (sq - leftSq) - (sum-left)*(sum-left)/float64(n-p)
		if cost := costL + costR; cost < best.cost {
			thr := (a + b) / 2
			if thr == b || math.IsInf(thr, 0) {
				thr = a
			}
			*best = cartSparseSplit{cost, thr, col, p}
		}
	}
	for j, e := range nz {
		if j == split && zeros > 0 {
			left, leftSq = prefix, prefixSq
			cut(j+zeros, 0, e.value)
		}
		v := r.yf[e.row]
		left += v
		leftSq += v * v
		if j+1 == split && zeros > 0 {
			cut(j+1, e.value, 0)
		} else if j+1 < len(nz) {
			p := j + 1
			if j >= split {
				p += zeros
			}
			cut(p, e.value, nz[j+1].value)
		}
	}
	return true
}
