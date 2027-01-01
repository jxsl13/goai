package classic

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestForestLevelOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 41))
	const d = 9
	rows, _ := knnGeometryData(273, d, "grid")
	special := []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.Copysign(0, -1), 0}
	for i, r := range rows {
		r[i%d] = special[i%len(special)]
	}
	for depth := 1; depth <= maxLevelDepth; depth++ {
		for _, k := range []int{2, 3, 17, 64} {
			const trees = 70
			roots := make([]*cartNode, trees)
			labels, means := make([]forestTree, trees), make([]forestTree, trees)
			var build func(int, bool) *cartNode
			build = func(level int, full bool) *cartNode {
				if level == 0 || !full && rng.IntN(3) == 0 {
					return &cartNode{leaf: true, predClass: rng.IntN(k), value: rng.NormFloat64()}
				}
				return &cartNode{feature: rng.IntN(d), threshold: float64(rng.IntN(4)), left: build(level-1, full), right: build(level-1, full)}
			}
			for j := range trees {
				roots[j] = build(depth, j%4 != 0)
				labels[j] = compactTree(roots[j], true)
				means[j] = compactTree(roots[j], false)
			}
			ids := make([]int, k)
			for j := range ids {
				ids[j] = j*7 - 13
			}
			cls := &RandomForestClassifier{classes: ids, nFeature: d, trees: joinShallow(labels, depth)}
			reg := &RandomForestRegressor{nFeature: d, trees: joinShallow(means, depth)}
			if cls.trees == nil || reg.trees == nil {
				t.Fatal("missing level layout")
			}
			for _, n := range []int{1, 2, 3, 4, 5, 6, 7, 8, 19, 128, 273} {
				a, err := cls.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				b, err := reg.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range rows[:n] {
					var votes [64]int
					var sum float64
					for _, root := range roots {
						leaf := walkOracle(root, row)
						votes[leaf.predClass]++
						sum += leaf.value
					}
					if a[i] != ids[mostVotes(votes[:k])] || math.Float64bits(b[i]) != math.Float64bits(sum/trees) {
						t.Fatalf("depth=%d classes=%d rows=%d row=%d", depth, k, n, i)
					}
				}
			}
		}
	}
}

func TestForestLevelFallback(t *testing.T) {
	for _, depth := range []int{-1, 0, 3, maxLevelDepth + 1} {
		trees := []forestTree{{{value: 1}}, {{value: 2}}}
		if joinShallow(trees, depth) != nil || trees[0] == nil {
			t.Fatalf("depth=%d accepted sparse or unsupported layout", depth)
		}
	}
}

func TestForestLevelPaddingLimit(t *testing.T) {
	// Two full trees and one root leaf need 21 slots rather than 15.
	// Replacing a second tree with a leaf would require over twice as many.
	full := forestTree{{left: 1}, {left: 2}, {left: 3}, {value: 1}, {value: 2}, {value: 3}, {value: 4}}
	leaf := forestTree{{value: 42}}
	if joinShallow([]forestTree{full, full, leaf}, 2) == nil {
		t.Fatal("unexpected fallback")
	}
	if joinShallow([]forestTree{full, leaf, leaf}, 2) != nil {
		t.Fatal("excessive padding")
	}
}
