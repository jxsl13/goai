package classic

// Prefer streaming when roughly one pair in twenty is adjacent.
// Sampling affects only the choice of search, never membership.
func (m *DBSCAN) denseSample(x [][]float64, eps2 float64) bool {
	hits := 0
	for i := range 256 {
		if m.dist(x[i*len(x)/256], x[((i*37+13)%256)*len(x)/256], eps2) {
			hits++
			if hits >= 12 {
				return true
			}
		}
	}
	return false
}

// fitTree uses a private index. Count only up to the core threshold while
// all leaves are immutable, then consume them in seed order. Thus storage
// depends on point count rather than the number of edges in the graph.
func (m *DBSCAN) fitTree(tree *ballTree, x [][]float64, labels []int, eps2 float64) {
	if tree == nil {
		tree = buildBallTree(x, ballMetricOfDBSCAN(m.cfg.metric))
	}
	s := densitySearch{tree: tree, eps: m.cfg.eps, eps2: eps2, cut: m.cfg.eps*(1+pruneSlack) + pruneSlack, labels: labels, core: m.core}
	parallelBands(len(labels), len(labels), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			s.core[i] = s.remaining(tree.root, tree.pts[i], m.cfg.minSamples) == 0
		}
	})
	for i := range labels {
		if labels[i] >= 0 || !s.core[i] {
			continue
		}
		s.stack = append(s.stack, i)
		labels[i] = s.id
		for len(s.stack) > 0 {
			last := len(s.stack) - 1
			s.cur = s.stack[last]
			s.stack = s.stack[:last]
			tree.root = s.claim(tree.root, tree.pts[s.cur])
			if tree.root == nil {
				return
			}
		}
		s.id++
	}
}

type densitySearch struct {
	tree           *ballTree
	eps, eps2, cut float64
	labels, stack  []int
	core           []bool
	id, cur        int
}

func (s *densitySearch) remaining(n *ballNode, q []float64, left int) int {
	if s.tree.dist(q, n.centroid)-n.radius > s.cut {
		return left
	}
	if n.idx == nil {
		left = s.remaining(n.left, q, left)
		if left > 0 {
			return s.remaining(n.right, q, left)
		}
		return 0
	}
	for _, i := range n.idx {
		if s.tree.within(q, s.tree.pts[i], s.eps, s.eps2) {
			left--
			if left == 0 {
				break
			}
		}
	}
	return left
}

// Deleting points leaves each ancestor ball conservative. Collapse empty
// branches so later searches skip even the distance checks for them.
func (s *densitySearch) claim(n *ballNode, q []float64) *ballNode {
	if s.tree.dist(q, n.centroid)-n.radius > s.cut {
		return n
	}
	if n.idx == nil {
		n.left = s.claim(n.left, q)
		n.right = s.claim(n.right, q)
		if n.left == nil {
			return n.right
		}
		if n.right == nil {
			return n.left
		}
		return n
	}
	for k := 0; k < len(n.idx); {
		i := n.idx[k]
		if !s.tree.within(q, s.tree.pts[i], s.eps, s.eps2) {
			k++
			continue
		}
		last := len(n.idx) - 1
		n.idx[k] = n.idx[last]
		n.idx = n.idx[:last]
		s.labels[i] = s.id
		if i != s.cur && s.core[i] {
			s.stack = append(s.stack, i)
		}
	}
	if len(n.idx) == 0 {
		return nil
	}
	return n
}
