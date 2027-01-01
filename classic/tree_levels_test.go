package classic

import (
	"math"
	"testing"
)

func TestCartLevelRouting(t *testing.T) {
	classes := []int{math.MinInt, 7, math.MaxInt}
	for depth := 0; depth <= 9; depth++ {
		var build func(int, int) *cartNode
		build = func(level, i int) *cartNode {
			if level == depth || (level == 2 && i == 4) {
				v := math.Copysign(float64(i%13), -1)
				return &cartNode{leaf: true, predClass: i % 3, value: v}
			}
			return &cartNode{feature: level, threshold: float64(level), left: build(level+1, i*2), right: build(level+1, i*2+1)}
		}
		root := build(0, 1)
		a := &DecisionTreeClassifier{root: root, nFeature: 9, classes: classes}
		b := &DecisionTreeRegressor{root: root, nFeature: 9}
		a.nodes, a.levels = cartLayout(root, true)
		b.nodes, b.levels = cartLayout(root, false)
		if (depth <= cartMaxLevels && a.levels != depth+1) || (depth > cartMaxLevels && a.levels != 0) || b.levels != a.levels {
			t.Fatalf("depth %d layout %d %d", depth, a.levels, b.levels)
		}
		x := make([][]float64, 2055)
		for i := range x {
			row := make([]float64, 9)
			for j := range row {
				row[j] = float64(j)
				if i&(1<<j) != 0 {
					row[j] = math.Nextafter(row[j], math.Inf(1))
				}
				if i >= 1024 && i%9 == j {
					row[j] = math.NaN()
				}
			}
			x[i] = row
		}
		for _, n := range []int{0, 1, 7, 8, 9, 65, 257, 1023, 1024, 1025, 2055} {
			labels, err := a.Predict(x[:n])
			if err != nil {
				t.Fatal(err)
			}
			values, err := b.Predict(x[:n])
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range x[:n] {
				node := root
				for !node.leaf {
					if row[node.feature] <= node.threshold {
						node = node.left
					} else {
						node = node.right
					}
				}
				if labels[i] != classes[node.predClass] || math.Float64bits(values[i]) != math.Float64bits(node.value) {
					t.Fatalf("depth %d batch %d row %d", depth, n, i)
				}
			}
		}
	}
}

func TestCartLevelPaddingLimit(t *testing.T) {
	n := &cartNode{leaf: true}
	for range 4 {
		n = &cartNode{left: n, right: &cartNode{leaf: true}}
	}
	nodes, levels := cartLayout(n, false)
	if levels != 0 || len(nodes) != 9 {
		t.Fatalf("unexpected layout levels=%d nodes=%d", levels, len(nodes))
	}
}
