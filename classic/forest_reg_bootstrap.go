package classic

import "math"

// For all-feature trees, rank each distinct (column,value) once.
// Equal entries share a rank so the bootstrap draw order breaks ties.
// Positive and negative zeros are kept out of the nonzero buckets.
type bootstrapRanks struct {
	rank     []int
	groups   int
	negative []uint32
}

func rankBootstrap(x CSR) *bootstrapRanks {
	b := &bootstrapRanks{rank: make([]int, len(x.Values))}
	next := make([]int, len(x.RowPtr)-1)
	copy(next, x.RowPtr)

	// cartEntries visits features in increasing order. Within each
	// canonical CSR row the next nonzero therefore has this feature.
	var prev cartEntry
	for i, e := range cartEntries(x) {
		if i == 0 || e.feature != prev.feature || e.value != prev.value {
			b.groups++
		}
		j := next[e.row]
		for x.Values[j] == 0 {
			j++
		}
		b.rank[j] = b.groups
		next[e.row] = j + 1
		prev = e
	}
	// Negative zero has a separate draw list for each affected
	// feature. Assign these buckets after all nonzero ranks.
	var ids map[uint32]int
	for j, v := range x.Values {
		if v != 0 || !math.Signbit(v) {
			continue
		}
		if ids == nil {
			ids = make(map[uint32]int)
		}
		f := uint32(x.ColInd[j])
		if ids[f] == 0 {
			b.negative = append(b.negative, f)
			ids[f] = b.groups + len(b.negative)
		}
		b.rank[j] = ids[f]
	}
	return b
}

type bootstrapWorker struct {
	sparseRegressionTree
	cursor      []int
	data        []cartEntry
	negativeIDs []int
}

func (b *bootstrapRanks) worker(n int, cfg cartConfig, dense bool) *bootstrapWorker {
	c := &cartBuilder{cfg: cfg, regression: true, yf: make([]float64, n), goLeft: make([]uint8, n), part: make([]int, n)}
	if dense {
		c.x = make([][]float64, n)
	}
	w := &bootstrapWorker{
		sparseRegressionTree: sparseRegressionTree{cartBuilder: c, order: make([]cartEntry, n)},
		cursor:               make([]int, b.groups+1+len(b.negative)),
	}
	if len(b.negative) > 0 {
		w.negative = make(map[uint32][]int, len(b.negative))
	}
	return w
}

func (w *bootstrapWorker) build(b *bootstrapRanks, x CSR, dense [][]float64, y []float64, idx []int) forestTree {
	clear(w.cursor)
	clear(w.negative)
	for h, i := range idx {
		w.yf[h] = y[i]
		if dense != nil {
			w.x[h] = dense[i]
		}
		for _, g := range b.rank[x.RowPtr[i]:x.RowPtr[i+1]] {
			w.cursor[g]++
		}
	}
	// Rank zero denotes explicit positive zeros, which remain implicit.
	total := 0
	for g := 1; g <= b.groups; g++ {
		count := w.cursor[g]
		w.cursor[g] = total
		total += count
	}
	if len(b.negative) > 0 {
		offset := 0
		for g := b.groups + 1; g < len(w.cursor); g++ {
			count := w.cursor[g]
			w.cursor[g] = offset
			offset += count
		}
		w.negativeIDs = grownTo(w.negativeIDs, offset)
	}
	w.data = grownTo(w.data, total)
	w.tmp = grownTo(w.tmp, total)
	// Use draw IDs throughout the tree. The worker no longer needs
	// the source ID after scattering that row, so reuse idx in place.
	for h, i := range idx {
		for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
			g := b.rank[j]
			if g > b.groups {
				w.negativeIDs[w.cursor[g]] = h
				w.cursor[g]++
			} else if g > 0 {
				w.data[w.cursor[g]] = cartEntry{value: x.Values[j], row: uint32(h), feature: uint32(x.ColInd[j])}
				w.cursor[g]++
			}
		}
		idx[h] = h
	}
	start := 0
	for j, f := range b.negative {
		end := w.cursor[b.groups+1+j]
		if end > start {
			w.negative[f] = w.negativeIDs[start:end:end]
		}
		start = end
	}
	// The target buffer belongs to this bootstrap draw sequence.
	copy(w.masked, w.yf)
	w.nodeSlab = w.nodeSlab[:0]
	return compactTree(w.grow(idx, w.data, 0), false)
}
