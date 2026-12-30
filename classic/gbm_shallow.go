package classic

// A depth-three tree has at most seven splits. Store the levels together
// and replicate a terminal value over all its possible descendants, so a
// prediction uses three indexed comparisons with no pointer traversal.
type gbmShallow struct {
	features   [7]int
	thresholds [7]float64
	leaves     [8]float64
}

func packGBM(trees []*gbmTree, maxDepth, width int) []gbmShallow {
	if maxDepth != 3 || width == 0 {
		return nil
	}
	out := make([]gbmShallow, len(trees))
	for i, t := range trees {
		out[i].put(t.root, 0)
	}
	return out
}

func (t *gbmShallow) put(node *gbmNode, pos int) {
	if pos >= 7 {
		t.leaves[pos-7] = node.value
		return
	}
	if node.leaf {
		t.put(node, 2*pos+1)
		t.put(node, 2*pos+2)
		return
	}
	t.features[pos] = node.feature
	t.thresholds[pos] = node.threshold
	t.put(node.left, 2*pos+1)
	t.put(node.right, 2*pos+2)
}

func (t *gbmShallow) side(row []float64, i int) int {
	side := 1
	if row[t.features[i]] <= t.thresholds[i] {
		side = 0
	}
	return side
}

func (t *gbmShallow) predict(row []float64) float64 {
	p := t.side(row, 0)
	p = p*2 + t.side(row, p+1)
	return t.leaves[p*2+t.side(row, p+3)]
}
