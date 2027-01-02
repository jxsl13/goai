package classic

import (
	"slices"
	"testing"
)

// Reconstruct each leaf from the original bootstrap stream, without
// using the builder's histograms or the compact probability tables.
func checkSoftForest(t *testing.T, m *RandomForestClassifier, x [][]float64, y []int, q [][]float64) {
	t.Helper()
	classes, ids := encodeLabels(y)
	k := len(classes)
	scores := gmmRows(len(q), k)
	rng := lcg{state: seedState(m.cfg.seed)}
	for tree, root := range m.trees.roots {
		leaf := func(row []float64) int {
			p := root
			for m.trees.nodes[p].left != 0 {
				node := m.trees.nodes[p]
				p += int(node.left)
				if row[node.feature] > node.value {
					p++
				}
			}
			return p
		}
		counts := map[int][]int{}
		for range x {
			i := rng.intn(len(x))
			p := leaf(x[i])
			if counts[p] == nil {
				counts[p] = make([]int, k+1)
			}
			counts[p][ids[i]]++
			counts[p][k]++
		}
		rng.next()
		for i, row := range q {
			p := leaf(row)
			bins := counts[p]
			if bins == nil {
				t.Fatalf("tree %d reached empty leaf %d", tree, p)
			}
			for c := range k {
				scores[i][c] += float64(bins[c]) / float64(bins[k])
			}
		}
	}
	want := make([]int, len(q))
	for i, v := range scores {
		want[i] = classes[mostVotes(v)]
	}
	for _, n := range []int{0, 1, 31, 32, 129, len(q)} {
		got, err := m.Predict(q[:n])
		if err != nil || !slices.Equal(got, want[:n]) {
			t.Fatalf("dense n=%d err=%v", n, err)
		}
		a := olsCSR(q)
		a.RowPtr = a.RowPtr[:n+1]
		a.Values = a.Values[:a.RowPtr[n]]
		a.ColInd = a.ColInd[:len(a.Values)]
		got, err = m.PredictCSR(a)
		if err != nil || !slices.Equal(got, want[:n]) {
			t.Fatalf("CSR n=%d err=%v", n, err)
		}
	}
}

func TestForestSoftVoting(t *testing.T) {
	for _, tc := range []sparseTreeCase{
		{"control", 129, 9, 3, 0, 3, Gini},
		{"wide", 257, 129, 5, 4, 5, Entropy},
		{"binary", 256, 128, 4, 6, 3, Gini},
		{"wide", 135, 2051, 4, 3, 5, Gini},
	} {
		x, y, q, _ := tc.data()
		if tc.name == "binary" {
			for _, rows := range [][][]float64{x, q} {
				for _, row := range rows {
					for j, v := range row {
						if v != 0 {
							row[j] = 1
						}
					}
				}
			}
		}
		for _, features := range []int{0, tc.d} {
			m := NewRandomForestClassifier(WithForestSoftVoting(), WithSeed(73), WithForestCriterion(tc.criterion), WithNumTrees(17), WithMaxFeatures(features), WithForestMaxDepth(tc.depth))
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			checkSoftForest(t, m, x, y, q[:513])
			if err := m.FitCSR(olsCSR(x), y); err != nil {
				t.Fatal(err)
			}
			checkSoftForest(t, m, x, y, q[:513])
		}
	}
}

func TestForestSoftTie(t *testing.T) {
	m := &RandomForestClassifier{classes: []int{-1, 7}, nFeature: 1, trees: &forest{roots: []int{0}, nodes: forestTree{{value: -1}}, soft: []leafVotes{{ends: []int{2}, mass: []leafMass{{0, .5}, {1, .5}}}}}}
	pred, err := m.Predict([][]float64{{0}})
	if err != nil || pred[0] != -1 {
		t.Fatal(pred, err)
	}
}

func TestForestSoftRefit(t *testing.T) {
	m := NewRandomForestClassifier(WithForestSoftVoting(), WithNumTrees(7), WithForestMaxDepth(1), WithSeed(17))
	x := gmmRows(129, 2)
	y := make([]int, len(x))
	q := gmmRows(129, 2)
	for i, row := range x {
		row[0] = float64(i % 2)
		y[i] = 3*i - 17 // some classes absent from each bootstrap
		q[i][0] = row[0]
	}
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	checkSoftForest(t, m, x, y, q)
	for i := range y {
		y[i] = 42
	}
	if err := m.FitCSR(olsCSR(x), y); err != nil {
		t.Fatal(err)
	}
	checkSoftForest(t, m, x, y, q)

	opts := []ForestOption{WithSeed(31), WithNumTrees(5)}
	a := NewRandomForestRegressor(opts...)
	b := NewRandomForestRegressor(append(opts, WithForestSoftVoting())...)
	targets := make([]float64, len(x))
	for i := range targets {
		targets[i] = float64(i)
	}
	for _, model := range []*RandomForestRegressor{a, b} {
		if err := model.Fit(x, targets); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(a.trees.nodes, b.trees.nodes) || b.trees.soft != nil {
		t.Fatal("voting option changed regression")
	}
}
