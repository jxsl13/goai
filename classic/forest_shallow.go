package classic

// Store shallow forests in level order so that every child location
// follows directly from its path. Copy an early leaf to both children
// until the last level. Allow up to 50% extra nodes. Limit the tree count to bound
// work per assembly call.
func joinShallow(trees []forestTree, depth int) *forest {
	if depth < 1 || depth > maxLevelDepth || len(trees) > 4096 {
		return nil
	}
	size := (2 << depth) - 1
	total := 0
	for _, tree := range trees {
		total += len(tree)
	}
	if len(trees)*size > total+total/2 {
		return nil
	}
	f := &forest{depth: depth, roots: make([]int, len(trees)), nodes: make(forestTree, len(trees)*size)}
	for i, t := range trees {
		start := i * size
		f.roots[i] = start
		f.nodes[start:start+size].putLevel(t, 0, 0)
		trees[i] = nil
	}
	return f
}

func (dst forestTree) putLevel(src forestTree, from, pos int) {
	n := src[from]
	dst[pos] = n
	left := 2*pos + 1
	if left >= len(dst) {
		return
	}
	a, b := from, from
	if n.left != 0 {
		a = from + int(n.left)
		b = a + 1
		dst[pos].left = uint32(left - pos)
	}
	dst.putLevel(src, a, left)
	dst.putLevel(src, b, left+1)
}

func (f *forest) binaryLabel(classes []int, ones float64) int {
	if int(ones) > len(f.roots)/2 {
		return classes[1]
	}
	return classes[0]
}
