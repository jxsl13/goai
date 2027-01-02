package classic

import "sync"

const boostSlots = 512

// Translate only the features tested by this ensemble. The table
// stores one-based IDs, so a clear of positions resets the mapping.
// Workers read the same immutable projection for one prediction call.
type boostProjection struct {
	keys      [boostSlots]int
	positions [boostSlots]uint16
	width     int
	packed    []gbmShallow
	nodes     forestTree
	roots     []int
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
