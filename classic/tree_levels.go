package classic

// A complete level layout lets a split append one path bit. Bound
// padding to twice the original node count and at most 511 nodes.
func cartLayout(root *cartNode, classify bool) (forestTree, int) {
	count := treeSize(root)
	if count <= (2<<cartMaxLevels)-1 {
		depth := cartDepth(root, 0)
		size := (2 << depth) - 1
		if depth <= cartMaxLevels && size <= 2*count {
			levels := make(forestTree, size)
			levels.cartFill(root, 0, classify)
			return levels, depth + 1
		}
	}
	t := make(forestTree, 1, count)
	t.put(0, root, classify)
	return t, 0
}

// Replicate early leaves to the final level. Their feature stays zero
// so either branch reads a valid coordinate and returns the same value.
func (t forestTree) cartFill(n *cartNode, i int, classify bool) {
	left := 2*i + 1
	if n.leaf {
		v := n.value
		if classify {
			v = float64(n.predClass)
		}
		t[i].value = v
		if left < len(t) {
			t.cartFill(n, left, classify)
			t.cartFill(n, left+1, classify)
		}
		return
	}
	t[i] = forestNode{n.threshold, uint32(left - i), uint32(n.feature)}
	t.cartFill(n.left, left, classify)
	t.cartFill(n.right, left+1, classify)
}

func cartDepth(n *cartNode, level int) int {
	if n.leaf || level > cartMaxLevels {
		return level
	}
	return max(cartDepth(n.left, level+1), cartDepth(n.right, level+1))
}

func cartSerial(n, depth int) bool {
	if depth == 0 {
		return true
	}
	if depth < 0 {
		return n < 512
	}
	return n*depth <= 8192
}

func (t forestTree) cartNext(i int, row []float64) int {
	node := t[i]
	side := 1
	if row[node.feature] <= node.value {
		side = 0
	}
	return i*2 + 1 + side
}

func cartLevels[T int | float64](t forestTree, depth int, rows [][]float64, out []T, classes []int) {
	if depth == 0 {
		v := T(t[0].value)
		if classes != nil {
			v = T(classes[int(t[0].value)])
		}
		for i := range out {
			out[i] = v
		}
		return
	}
	n := cartPrefix(t, depth, rows, out, classes)
	rows, out = rows[n:], out[n:]
	for i, row := range rows {
		p := t.cartNext(0, row)
		if depth >= 2 {
			p = t.cartNext(p, row)
		}
		if depth >= 3 {
			p = t.cartNext(p, row)
		}
		for j := 3; j < depth; j++ {
			p = t.cartNext(p, row)
		}
		v := t[p].value
		if classes != nil {
			out[i] = T(classes[int(v)])
		} else {
			out[i] = T(v)
		}
	}
}
