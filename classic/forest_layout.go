package classic

import "slices"

// walkBlock bounds how many descents advance together. Its scratch stays on the
// stack, and the default forest of 100 trees fits in one block.
const walkBlock = 128

// Siblings occupy adjacent slots. An offset of zero marks a leaf, whose value
// is its mean target, class index or negative soft-vote reference.
// A leaf keeps feature zero so that reading
// its feature is valid for every row.
//
// Offsets are relative to the node itself, so trees can be concatenated without
// rewriting them and only a single tree is subject to the 32-bit range. A tree
// has fewer than 2n nodes for n training rows.
type forestNode struct {
	value   float64 // split threshold, leaf mean or leaf class
	left    uint32  // distance to the left child
	feature uint32
}

type forestTree []forestNode

// forest stores all trees back to back. Tree i starts at roots[i].
type forest struct {
	soft  []leafVotes
	depth int // nonzero for complete level-order storage
	nodes forestTree
	roots []int
}

func joinTrees(trees []forestTree) *forest {
	size := 0
	for _, t := range trees {
		size += len(t)
	}
	f := &forest{nodes: make(forestTree, 0, size), roots: make([]int, len(trees))}
	for i, t := range trees {
		f.roots[i] = len(f.nodes)
		f.nodes = append(f.nodes, t...)
		trees[i] = nil
	}
	return f
}

func (b *cartBuilder) buildForestTree(n, d int) forestTree {
	if !b.subsampled(d) {
		if b.binary != nil {
			return compactTree(b.buildBits(n, d), true)
		}
		// The all-feature path uses the same presort as a standalone tree.
		b.initColumns(n, d)
		return compactTree(b.build(0, n, 0), !b.regression)
	}
	b.initIdx(n)
	defer b.release()
	sc := b.scratch
	sc.nodes = append(sc.nodes[:0], forestNode{})
	root := b.buildIdx(b.allIdx(n), 0)
	sc.nodes[0] = root
	return slices.Clone(sc.nodes)
}

// at converts a child's absolute slot to an offset from the node's own slot.
func (n forestNode) at(pos int) forestNode {
	if n.left != 0 {
		n.left -= uint32(pos)
	}
	return n
}

func treeSize(node *cartNode) int {
	if node.leaf {
		return 1
	}
	return 1 + treeSize(node.left) + treeSize(node.right)
}

// compactTree stores class indices as leaf values when classify is set and
// target means otherwise.
func compactTree(root *cartNode, classify bool) forestTree {
	t := make(forestTree, 1, treeSize(root))
	t.put(0, root, classify)
	return t
}

func (t *forestTree) put(pos int, node *cartNode, classify bool) {
	if node.leaf {
		(*t)[pos].value = node.value
		if classify {
			(*t)[pos].value = float64(node.predClass)
		}
		return
	}
	left := len(*t)
	(*t)[pos] = forestNode{node.threshold, uint32(left - pos), uint32(node.feature)}
	*t = append(*t, forestNode{}, forestNode{})
	t.put(left, node.left, classify)
	t.put(left+1, node.right, classify)
}

// predict returns the value of the leaf that row reaches.
func (t forestTree) predict(row []float64) float64 {
	p := 0
	n := t[0]
	for n.left != 0 {
		left := p + int(n.left)
		p = left + 1
		if row[n.feature] <= n.value {
			p = left
		}
		n = t[p]
	}
	return n.value
}

// leaves stores in out[i] the value of the leaf that row reaches in the tree at roots[i].
//
// One descent is a chain of dependent loads. Advancing every unfinished tree by
// one level per sweep lets those loads overlap. Finished trees are dropped by
// not advancing the write position, which avoids an unpredictable branch for
// each leaf. There may be at most walkBlock roots.
func (t forestTree) leaves(roots []int, row []float64, out *[walkBlock]float64) {
	if nativeLeaves(t, roots, row, out) {
		return
	}
	const mask = walkBlock - 1
	var pos [walkBlock]int
	var id [walkBlock]uint8
	active := copy(pos[:], roots)
	for i := range active {
		id[i&mask] = uint8(i)
	}
	for active > 0 {
		kept := 0
		for i := range active {
			p, tree := pos[i&mask], id[i&mask]
			n := &t[p]
			left := p + int(n.left)
			next := left + 1
			if row[n.feature] <= n.value {
				next = left
			}
			out[tree&mask] = n.value
			pos[kept&mask], id[kept&mask] = next, tree
			advanced := kept + 1
			if n.left == 0 {
				advanced = kept
			}
			kept = advanced
		}
		active = kept
	}
}

// leavesRows is the counterpart of leaves for many rows in the tree at root.
// It reuses the cached tree, which matters once a forest outgrows the cache.
// There may be at most walkBlock rows.
func (t forestTree) leavesRows(root int, rows [][]float64, out *[walkBlock]float64) {
	if nativeLeavesRows(t, root, rows, out) {
		return
	}
	const mask = walkBlock - 1
	var pos [walkBlock]int
	var id [walkBlock]uint8
	active := min(len(rows), walkBlock)
	for i := range active {
		pos[i&mask], id[i&mask] = root, uint8(i)
	}
	for active > 0 {
		kept := 0
		for i := range active {
			p, r := pos[i&mask], id[i&mask]
			n := &t[p]
			left := p + int(n.left)
			next := left + 1
			if rows[r][n.feature] <= n.value {
				next = left
			}
			out[r&mask] = n.value
			pos[kept&mask], id[kept&mask] = next, r
			advanced := kept + 1
			if n.left == 0 {
				advanced = kept
			}
			kept = advanced
		}
		active = kept
	}
}

// acrossRows reports whether walking n rows through one tree at a time beats
// walking one row through all trees. The wider side keeps more loads in flight.
// With a native group kernel, prefer contiguous groups of rows.
func (f *forest) acrossRows(n int) bool { return useRowGroups && n >= 32 || len(f.roots) < min(n, 24) }

// sum adds the leaf values of one row in ascending tree order.
func (f *forest) sum(row []float64) float64 {
	var leaf [walkBlock]float64
	var s float64
	for roots := f.roots; len(roots) > 0; {
		k := min(walkBlock, len(roots))
		f.nodes.leaves(roots[:k], row, &leaf)
		for _, value := range leaf[:k] {
			s += value
		}
		roots = roots[k:]
	}
	return s
}

// sumRows adds each tree's leaf values to out in ascending tree order.
func (f *forest) sumRows(rows [][]float64, out []float64) {
	var leaf [walkBlock]float64
	for len(rows) > 0 {
		k := min(walkBlock, len(rows))
		for _, root := range f.roots {
			f.nodes.leavesRows(root, rows[:k], &leaf)
			for i, value := range leaf[:k] {
				out[i] += value
			}
		}
		rows, out = rows[k:], out[k:]
	}
}
