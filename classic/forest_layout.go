package classic

import "slices"

// Siblings occupy adjacent slots. A zero left index marks a leaf,
// where the two remaining fields hold the class index and target mean.
type forestNode struct {
	left  int
	index int     // split feature or leaf class
	value float64 // split threshold or leaf mean
}

type forestTree []forestNode

func (b *cartBuilder) buildForestTree(n, d int) forestTree {
	if !b.subsampled(d) {
		// The all-feature path uses the same presort as a standalone tree.
		b.initColumns(n, d)
		return compactForest(b.build(0, n, 0))
	}
	b.initIdx(n)
	defer b.release()
	sc := b.scratch
	sc.nodes = append(sc.nodes[:0], forestNode{})
	root := b.buildIdx(b.allIdx(n), 0)
	sc.nodes[0] = root
	return slices.Clone(sc.nodes)
}

func forestSize(node *cartNode) int {
	if node.leaf {
		return 1
	}
	return 1 + forestSize(node.left) + forestSize(node.right)
}

func compactForest(root *cartNode) forestTree {
	t := make(forestTree, 1, forestSize(root))
	t.put(0, root)
	return t
}

func (t *forestTree) put(pos int, node *cartNode) {
	if node.leaf {
		(*t)[pos] = forestNode{index: node.predClass, value: node.value}
		return
	}
	left := len(*t)
	(*t)[pos] = forestNode{left, node.feature, node.threshold}
	*t = append(*t, forestNode{}, forestNode{})
	t.put(left, node.left)
	t.put(left+1, node.right)
}

func (t forestTree) predict(row []float64) forestNode {
	n := t[0]
	for n.left != 0 {
		n = t[n.next(row)]
	}
	return n
}

func (n forestNode) next(row []float64) int {
	next := n.left + 1
	if row[n.index] <= n.value {
		next = n.left
	}
	return next
}

// Interleave four independent descents until the first leaf. Finish
// deeper paths individually, without assuming that trees are balanced.
func (t forestTree) four(rows [][]float64) (forestNode, forestNode, forestNode, forestNode) {
	a, b, c, d := rows[0], rows[1], rows[2], rows[3]
	p, q, r, s := t[0], t[0], t[0], t[0]
	for p.left != 0 && q.left != 0 && r.left != 0 && s.left != 0 {
		p, q, r, s = t[p.next(a)], t[q.next(b)], t[r.next(c)], t[s.next(d)]
	}
	for p.left != 0 {
		p = t[p.next(a)]
	}
	for q.left != 0 {
		q = t[q.next(b)]
	}
	for r.left != 0 {
		r = t[r.next(c)]
	}
	for s.left != 0 {
		s = t[s.next(d)]
	}
	return p, q, r, s
}
