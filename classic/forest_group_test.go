package classic

import (
	"math"
	"testing"
)

func TestForestGroupedCounterLimit(t *testing.T) {
	for _, trees := range []int{65535, 65536} {
		f := &forest{nodes: make(forestTree, trees), roots: make([]int, trees)}
		for i := range f.roots {
			f.roots[i] = i
			f.nodes[i].value = 31
		}
		m := RandomForestClassifier{trees: f, classes: make([]int, 32), nFeature: 1}
		m.classes[31] = math.MaxInt
		rows := make([][]float64, 33)
		for i := range rows {
			rows[i] = []float64{float64(i)}
		}
		labels := make([]int, len(rows))
		m.vote(rows, labels)
		for i, v := range labels {
			if v != math.MaxInt {
				t.Fatalf("trees=%d i=%d label=%d", trees, i, v)
			}
		}
	}
}

func TestForestGroupedDivergence(t *testing.T) {
	// One row descends the entire chain. Peers stop at different levels.
	root := &cartNode{leaf: true, value: math.Copysign(0, -1)}
	for i := 95; i >= 0; i-- {
		root = &cartNode{threshold: float64(i), left: &cartNode{leaf: true, value: float64(i + 1)}, right: root}
	}
	f := joinTrees([]forestTree{{{value: 3}}, compactTree(root, false)})
	rows := make([][]float64, walkBlock)
	for i := range rows {
		rows[i] = []float64{float64(i % 13)}
		if i%16 == 3 {
			rows[i][0] = math.NaN()
		}
	}
	for n := 1; n <= walkBlock; n++ {
		var out [walkBlock]float64
		for i := range out {
			out[i] = -1
		}
		f.nodes.leavesRows(f.roots[1], rows[:n], &out)
		for i, row := range rows {
			want := -1.
			if i < n {
				want = walkOracle(root, row).value
			}
			if math.Float64bits(out[i]) != math.Float64bits(want) {
				t.Fatalf("n=%d row=%d got %v want %v", n, i, out[i], want)
			}
		}
	}
}
