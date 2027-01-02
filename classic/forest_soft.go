package classic

// WithForestSoftVoting makes a RandomForestClassifier choose the class
// with the highest average leaf probability. Each tree uses class
// frequencies among its bootstrap draws in the reached leaf. Ties
// favor the lowest label. This can improve sparse predictions when
// many trees reach mixed leaves. It stores additional leaf counts as
// probabilities and visits every tree. Regression ignores this option.
func WithForestSoftVoting() ForestOption {
	return func(c *forestConfig) { c.soft = true }
}

type leafMass struct {
	class       int
	probability float64
}

type leafVotes struct {
	ends []int
	mass []leafMass
}

// Pure leaves retain their ordinary class index. Negative values
// identify mixed leaves in this tree's compact probability table.
func (b *cartBuilder) leafClass(class, n int) int {
	v := b.soft
	if v == nil || b.totCnt[class] == n {
		return class
	}
	for c, count := range b.totCnt {
		if count > 0 {
			v.mass = append(v.mass, leafMass{c, float64(count) / float64(n)})
		}
	}
	v.ends = append(v.ends, len(v.mass))
	return -len(v.ends)
}

func (v *leafVotes) add(dst []float64, leaf int) {
	if leaf >= 0 {
		dst[leaf]++
		return
	}
	for _, p := range v.distribution(leaf) {
		dst[p.class] += p.probability
	}
}

// distribution is called only for mixed leaves (negative references).
func (v *leafVotes) distribution(leaf int) []leafMass {
	id := -leaf - 1
	start := 0
	if id > 0 {
		start = v.ends[id-1]
	}
	return v.mass[start:v.ends[id]]
}

func (m *RandomForestClassifier) softRows(x [][]float64, out []int) {
	k := len(m.classes)
	block := min(len(x), walkBlock, max(1, 2048/k))
	var local [256]float64
	votes := local[:]
	if k*block > len(local) {
		votes = make([]float64, k*block)
	}
	var leaf [walkBlock]float64
	for len(x) > 0 {
		n := min(len(x), block)
		clear(votes[:n*k])
		for t, root := range m.trees.roots {
			m.trees.nodes.leavesRows(root, x[:n], &leaf)
			for i, v := range leaf[:n] {
				m.trees.soft[t].add(votes[i*k:][:k], int(v))
			}
		}
		for i := range n {
			out[i] = m.classes[mostVotes(votes[i*k:][:k])]
		}
		x, out = x[n:], out[n:]
	}
}
