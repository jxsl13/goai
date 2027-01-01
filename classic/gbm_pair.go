package classic

import "math"

// A feature with two values has exactly one possible cut. The radix
// presort keeps equal values in sample order. Keeping a single ordered
// list per node therefore suffices for all left sums. The total and
// Newton leaf update still require first-feature order.
type pairGrower struct {
	*orderedGrower
	first []uint8
}

// orderedGrower shares stable sample selection and histogram storage
// between the exact two-value and ordinal paths.
type orderedGrower struct {
	*histBuilder
	ordered, right []int
	selected       []bool
}

func newPairGrower(c gbmConfig, x [][]float64, n, d int) *pairGrower {
	if n < gbmRadixCutoff || n > math.MaxInt32 || d < 8 || d > 1<<15 {
		return nil
	}
	// Reject most continuous inputs before allocating the code matrix.
	lo, hi := x[0][0], x[0][0]
	for _, r := range x[:32] {
		v := r[0]
		if v != lo && v != hi {
			if lo != hi {
				return nil
			}
			lo, hi = min(lo, v), max(hi, v)
		}
	}
	low, high := make([]float64, d), make([]float64, d)
	copy(low, x[0])
	copy(high, x[0])
	for _, r := range x[1:] {
		for j, v := range r {
			low[j] = min(low[j], v)
			high[j] = max(high[j], v)
		}
	}
	edges := make([][]float64, d)
	cuts := make([]float64, d)
	for j, a := range low {
		z := high[j]
		cut := (a + z) / 2
		if math.IsNaN(cut) || math.IsInf(cut, 0) || a != z && !(a <= cut && cut < z) {
			return nil
		}
		cuts[j] = cut
		edges[j] = cuts[j : j+1 : j+1]
	}
	codes := make([]uint16, n*d)
	first := make([]uint8, n)
	for i, r := range x {
		row := codes[i*d:][:d]
		for f, v := range r {
			u := math.Float64bits(v)
			a, z := math.Float64bits(low[f]), math.Float64bits(high[f])
			// Reject values other than the two extrema. A
			// negative zero has a separate radix key and must fall back.
			if (u != a && u != z) || u == 1<<63 {
				return nil
			}
			var side uint16
			if u != a {
				side = 1
			}
			row[f] = uint16(2*f) + side
		}
		first[i] = uint8(row[0])
	}
	return &pairGrower{first: first, orderedGrower: newOrderedGrower(c, n, d, codes, edges, 2, 1)}
}

func newOrderedGrower(c gbmConfig, n, d int, codes []uint16, edges [][]float64, levels, depth int) *orderedGrower {
	hist := make([][]histBin, depth)
	for i := range hist {
		hist[i] = make([]histBin, d*levels)
	}
	return &orderedGrower{
		histBuilder: &histBuilder{
			n: n, d: d, maxDepth: c.maxDepth, minLeaf: c.minSamplesLeaf, newton: c.newton,
			edges: edges, binned: codes, flat: true, nbins: levels, hist: hist,
			idxbuf: make([]int, n), contrib: make([]float64, n),
		},
		ordered: make([]int, n), right: make([]int, n), selected: make([]bool, n),
	}
}

func (b *orderedGrower) samples(y []float64, idx []int) []int {
	b.y = y
	b.wantContrib = len(idx) == b.n
	ids := b.idxbuf[:0]
	if b.wantContrib {
		for i := range b.n {
			ids = append(ids, i)
		}
	} else {
		for _, i := range idx {
			b.selected[i] = true
		}
		for i, yes := range b.selected {
			if yes {
				ids = append(ids, i)
				b.selected[i] = false
			}
		}
	}
	return ids
}

func (b *pairGrower) grow(y []float64, idx []int) *gbmTree {
	return &gbmTree{root: b.node(b.samples(y, idx), 0)}
}

func (b *pairGrower) node(ids []int, depth int) *gbmNode {
	// Restore the first column's order for the total. Keep the two
	// groups in row order, including after a subsampled round.
	l, r := 0, 0
	for _, i := range ids {
		side := int(b.first[i])
		b.ordered[l], b.right[r] = i, i
		l += 1 - side
		r += side
	}
	order := append(b.ordered[:l], b.right[:r]...)
	var total float64
	for _, i := range order {
		total += b.y[i]
	}
	n := len(ids)
	if depth < b.maxDepth && n >= 2*b.minLeaf {
		b.buildHist(ids, 0)
		best := gbmSplit{}
		for f := range b.d {
			bin := b.hist[0][2*f]
			nl := int(bin.cnt)
			nr := n - nl
			if nl < b.minLeaf || nr < b.minLeaf {
				continue
			}
			diff := bin.sum/float64(nl) - (total-bin.sum)/float64(nr)
			factor := float64(nl) * float64(nr) / float64(n)
			if gain := factor * diff * diff; gain > best.gain {
				best = gbmSplit{f, b.edges[f][0], gain}
			}
		}
		if best.gain > 0 {
			l, r := 0, 0
			for _, i := range ids {
				side := int(b.binned[i*b.d+best.feature] & 1)
				ids[l], b.right[r] = i, i
				l += 1 - side
				r += side
			}
			copy(ids[l:], b.right[:r])
			return &gbmNode{feature: best.feature, threshold: best.threshold, left: b.node(ids[:l], depth+1), right: b.node(ids[l:], depth+1)}
		}
	}
	return b.leafNode(order, total/float64(n))
}
