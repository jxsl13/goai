package classic

import (
	"math"
	"slices"
	"sync"
)

const boostSlots = 512
const boostIntervalBits = 10
const boostIntervalLimit = 1 << boostIntervalBits

// Translate only the features tested by this ensemble. The table
// stores one-based IDs, so a clear of positions resets the mapping.
// Workers read the same immutable projection for one prediction call.
type boostProjection struct {
	keys      [boostSlots]int
	positions [boostSlots]uint16
	direct    [2048]uint16
	width     int
	packed    []gbmShallow
	nodes     forestTree
	roots     []int
	cuts      []float64
	zero      [boostSlots / 2]struct {
		lo, hi float64
		cut    int
	}
	starts [boostSlots/2 + 1]int
}

var boostProjectionPool = sync.Pool{New: func() any { return new(boostProjection) }}

// Bound probing even for adversarial feature IDs. A failed insert
// rejects the whole projection. During scoring, a miss means no split
// can inspect this coordinate.
func (b *boostProjection) lookup(f int, insert bool) int {
	h := uint64(f) * 0x9e3779b97f4a7c15 >> 55
	for i := range 12 {
		pos := (int(h) + i) & (boostSlots - 1)
		id := b.positions[pos]
		if id == 0 {
			if !insert || b.width == boostSlots/2 {
				return -1
			}
			b.width++
			b.keys[pos] = f
			b.positions[pos] = uint16(b.width)
			if f < len(b.direct) {
				b.direct[f] = uint16(b.width)
			}
			return b.width - 1
		}
		if b.keys[pos] == f {
			return int(id) - 1
		}
	}
	return -1
}

// Convert pointer trees to the same relative sibling layout as
// forests. The node limit also bounds recursion on deep trees.
func (b *boostProjection) put(node *gbmNode, p int) bool {
	if node.leaf {
		b.nodes[p] = forestNode{value: node.value}
		return true
	}
	feature := b.lookup(node.feature, true)
	if feature < 0 || len(b.nodes)+2 > 1024 {
		return false
	}
	next := len(b.nodes)
	b.nodes[p] = forestNode{feature: uint32(feature), value: node.threshold, left: uint32(next - p)}
	b.nodes = append(b.nodes, forestNode{}, forestNode{})
	return b.put(node.left, next) && b.put(node.right, next+1)
}

func (b *boostProjection) prepare(trees []*gbmTree, packed []gbmShallow) bool {
	clear(b.positions[:])
	clear(b.direct[:])
	b.width = 0
	b.nodes = b.nodes[:0]
	b.roots = b.roots[:0]
	b.packed = b.packed[:0]
	for _, tree := range trees {
		if len(b.nodes) >= 1024 {
			return false
		}
		root := len(b.nodes)
		b.roots = append(b.roots, root)
		b.nodes = append(b.nodes, forestNode{})
		if !b.put(tree.root, root) {
			return false
		}
	}
	for i := range packed {
		tree := packed[i]
		for j, f := range tree.features {
			id := b.lookup(f, true)
			if id < 0 {
				return false
			}
			tree.features[j] = id
		}
		b.packed = append(b.packed, tree)
	}
	// A leaf-only tree still needs a valid feature zero for the
	// batched walker, which speculatively reads leaf coordinates.
	b.width = max(1, b.width)
	return true
}

// Collect each feature's thresholds in order. A query with just
// one active model feature follows the same paths as any other
// such query in its (lower, upper] interval.
func (b *boostProjection) intervals() bool {
	clear(b.starts[:b.width+1])
	for _, node := range b.nodes {
		if node.left != 0 {
			b.starts[node.feature+1]++
		}
	}
	for i := range b.packed {
		for _, f := range b.packed[i].features {
			b.starts[f+1]++
		}
	}
	for i := 1; i <= b.width; i++ {
		b.starts[i] += b.starts[i-1]
	}
	total := b.starts[b.width]
	b.cuts = grownTo(b.cuts, total)
	next := b.starts
	for _, node := range b.nodes {
		if node.left != 0 {
			b.cuts[next[node.feature]] = node.value
			next[node.feature]++
		}
	}
	for i := range b.packed {
		for j, f := range b.packed[i].features {
			b.cuts[next[f]] = b.packed[i].thresholds[j]
			next[f]++
		}
	}
	count := 0
	for i := 0; i < b.width; i++ {
		cuts := b.cuts[b.starts[i]:b.starts[i+1]]
		slices.Sort(cuts)
		if len(cuts) > 0 && math.IsNaN(cuts[0]) {
			return false
		}
		b.starts[i] = count
		cuts = slices.Compact(cuts)
		// Values in the interval containing zero can be dropped, even
		// if several stored model coordinates are present.
		low, high := math.Inf(-1), math.Inf(1)
		b.zero[i].cut = count
		for _, cut := range cuts {
			if cut >= 0 {
				high = cut
				break
			}
			low = cut
			b.zero[i].cut++
		}
		b.zero[i].lo, b.zero[i].hi = low, high
		count += copy(b.cuts[count:], cuts)
	}
	b.starts[b.width] = count
	return count+b.width < boostIntervalLimit
}

// A small sample avoids building interval tables when most rows
// would require a full walk anyway. A miss affects only dispatch.
func (b *boostProjection) sparseQueries(x CSR) bool {
	n := len(x.RowPtr) - 1
	multi := 0
	for i := range 32 {
		q := x.row(i * (n / 32))
		active := 0
		for j, f := range q.cols {
			if q.vals[j] != 0 && b.lookup(f, false) >= 0 {
				active++
				if active == 2 {
					multi++
					break
				}
			}
		}
		if multi > 8 {
			return false
		}
	}
	return true
}

// The first threshold at or above value determines every
// comparison on this feature, including equality at a split.
func (b *boostProjection) interval(id int, value float64) int {
	lo, hi := b.starts[id], b.starts[id+1]
	for lo < hi {
		mid := (lo + hi) / 2
		if value <= b.cuts[mid] {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo
}

// Gather a row and encode the decisions that differ from zero.
// With at most 64 cuts each threshold has its own bit. Otherwise
// only the all-zero projection and single-feature intervals have
// keys. Multiple effective features require an independent walk.
func (b *boostProjection) key(q csrRow, row []float64, compact bool) (int, uint64) {
	id := -1
	var code uint64
	for j, f := range q.cols {
		var h int
		if f < len(b.direct) {
			h = int(b.direct[f]) - 1
		} else {
			h = b.lookup(f, false)
		}
		if h < 0 {
			continue
		}
		v := q.vals[j]
		z := b.zero[h]
		if v > z.lo && v <= z.hi {
			continue
		}
		row[h] = v
		if compact {
			// XOR two low-bit masks to select exactly the crossed
			// thresholds. A shift by 64 gives an all-ones mask.
			code |= ((uint64(1) << b.interval(h, v)) - 1) ^ ((uint64(1) << z.cut) - 1)
		} else if id == -1 {
			id = h
		} else {
			id = -2
		}
	}
	if compact {
		return int(code * 0x9e3779b97f4a7c15 >> (64 - boostIntervalBits)), code
	}
	if id == -1 {
		return 0, 0
	}
	if id == -2 {
		return -1, 0
	}
	return 1 + id + b.interval(id, row[id]), 0
}

func (b *boostProjection) cached(x CSR, lo, hi int, out []float64, init, lr float64) {
	// The index references only completed rows within this worker.
	var seen [boostIntervalLimit]int
	var tags [boostIntervalLimit]uint64
	compact := b.starts[b.width] <= 64
	var row [boostSlots / 2]float64
	for i := lo; i < hi; i++ {
		clear(row[:b.width])
		key, code := b.key(x.row(i), row[:b.width], compact)
		if key >= 0 && seen[key] != 0 && tags[key] == code {
			out[i] = out[seen[key]-1]
			continue
		}
		sum := init
		for _, root := range b.roots {
			sum += lr * b.nodes[root:].predict(row[:b.width])
		}
		for j := range b.packed {
			sum += lr * b.packed[j].predict(row[:b.width])
		}
		out[i] = sum
		if key >= 0 {
			seen[key] = i + 1
			tags[key] = code
		}
	}
}

func (b *boostProjection) score(x CSR, lo, hi int, out []float64, init, lr float64) {
	var values [32 * (boostSlots / 2)]float64
	var rows [32][]float64
	for i := range rows {
		rows[i] = values[i*b.width:][:b.width:b.width]
	}
	for i := lo; i < hi; i += len(rows) {
		count := min(hi-i, len(rows))
		clear(values[:count*b.width])
		for r, row := range rows[:count] {
			q := x.row(i + r)
			for j, f := range q.cols {
				if id := b.lookup(f, false); id >= 0 {
					row[id] = q.vals[j]
				}
			}
		}
		if len(b.packed) != 0 {
			gbmScoreRows(init, lr, nil, b.packed, rows[:count], out[i:i+count])
		} else {
			var leaf [walkBlock]float64
			dst := out[i : i+count]
			for j := range dst {
				dst[j] = init
			}
			for _, root := range b.roots {
				b.nodes.leavesRows(root, rows[:count], &leaf)
				for j, v := range leaf[:count] {
					dst[j] += lr * v
				}
			}
		}
	}
}
