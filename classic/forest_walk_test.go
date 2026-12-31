package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// walkOracle descends one pointer node at a time, sharing nothing with the
// compact layout or its block kernels.
func walkOracle(n *cartNode, row []float64) *cartNode {
	for !n.leaf {
		if row[n.feature] <= n.threshold {
			n = n.left
		} else {
			n = n.right
		}
	}
	return n
}

// randomCART grows an unbalanced tree. Thresholds are small integers so that
// query values land exactly on them. Classes may outnumber features.
func randomCART(rng *rand.Rand, depth, features, classes int) *cartNode {
	if depth == 0 || rng.IntN(5) == 0 {
		return &cartNode{leaf: true, predClass: rng.IntN(classes), value: rng.NormFloat64()}
	}
	return &cartNode{
		feature: rng.IntN(features), threshold: float64(rng.IntN(7) - 3),
		left: randomCART(rng, depth-1, features, classes), right: randomCART(rng, depth-1, features, classes),
	}
}

func TestForestWalksMatchPointerTrees(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 9))
	special := []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.Copysign(0, -1), math.MaxFloat64}
	// Three features and up to 200 classes: a leaf must never index a row by class.
	const features = 3
	rows := make([][]float64, 2*walkBlock+3)
	for i := range rows {
		rows[i] = make([]float64, features)
		for j := range rows[i] {
			rows[i][j] = float64(rng.IntN(9) - 4)
			if rng.IntN(8) == 0 {
				rows[i][j] = special[rng.IntN(len(special))]
			}
		}
	}
	for _, classes := range []int{1, 2, 7, 200} {
		for _, trees := range []int{1, 2, 23, 24, walkBlock - 1, walkBlock, walkBlock + 1, 2*walkBlock + 5} {
			roots := make([]*cartNode, trees)
			labels, means := make([]forestTree, trees), make([]forestTree, trees)
			for i := range roots {
				roots[i] = randomCART(rng, i%9, features, classes)
				labels[i], means[i] = compactTree(roots[i], true), compactTree(roots[i], false)
			}
			ids := make([]int, classes)
			for i := range ids {
				ids[i] = 10 * i
			}
			cls := &RandomForestClassifier{trees: joinTrees(labels), classes: ids, nFeature: features}
			reg := &RandomForestRegressor{trees: joinTrees(means), nFeature: features}
			one := &DecisionTreeClassifier{root: roots[trees-1], classes: ids, nFeature: features}
			one.nodes = compactTree(one.root, true)
			mean := &DecisionTreeRegressor{root: one.root, nFeature: features}
			mean.nodes = compactTree(mean.root, false)
			for _, n := range []int{0, 1, 2, 3, 4, 5, 23, 24, 25, 63, 64, walkBlock - 1, walkBlock, walkBlock + 1, len(rows)} {
				gotClass, err := cls.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				cls.quick = true
				quick, err := cls.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				cls.quick = false
				if !slices.Equal(gotClass, quick) {
					t.Fatalf("classes=%d trees=%d n=%d: walks disagree", classes, trees, n)
				}
				gotMean, err := reg.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				oneClass, err := one.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				oneMean, err := mean.Predict(rows[:n])
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range rows[:n] {
					votes := make([]int, classes)
					var sum float64
					for _, root := range roots {
						leaf := walkOracle(root, row)
						votes[leaf.predClass]++
						sum += leaf.value
					}
					if want := ids[mostVotes(votes)]; gotClass[i] != want {
						t.Fatalf("classes=%d trees=%d n=%d row %d: label %d, want %d", classes, trees, n, i, gotClass[i], want)
					}
					if want := sum / float64(trees); math.Float64bits(gotMean[i]) != math.Float64bits(want) {
						t.Fatalf("classes=%d trees=%d n=%d row %d: mean %v, want %v", classes, trees, n, i, gotMean[i], want)
					}
					leaf := walkOracle(one.root, row)
					if oneClass[i] != ids[leaf.predClass] || math.Float64bits(oneMean[i]) != math.Float64bits(leaf.value) {
						t.Fatalf("classes=%d n=%d row %d: single tree got %d, %v", classes, n, i, oneClass[i], oneMean[i])
					}
				}
			}
		}
	}
}

func TestForestOneRowScratchStaysOnStack(t *testing.T) {
	x, labels, y := requestData(400, 6, 3)
	cls, reg := NewRandomForestClassifier(), NewRandomForestRegressor()
	if err := cls.Fit(x, labels); err != nil {
		t.Fatal(err)
	}
	if err := reg.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	// Only the prediction result escapes.
	for name, f := range map[string]func(){
		"classifier": func() { _, _ = cls.Predict(x[:1]) },
		"regressor":  func() { _, _ = reg.Predict(x[:1]) },
	} {
		if n := testing.AllocsPerRun(100, f); n > 1 {
			t.Errorf("%s: %v allocations per one-row prediction, want at most 1", name, n)
		}
	}
}

func TestForestCompactionOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(277, 41))
	const d = 9
	trees := make([]forestTree, walkBlock)
	rows := make([][]float64, walkBlock)
	for i := range trees {
		trees[i] = compactTree(randomCART(rng, i%13, d, 2), false)
		row := make([]float64, d+3)
		rows[i] = row[i%4:][:d]
		for j := range rows[i] {
			rows[i][j] = float64(rng.IntN(9) - 4)
		}
		rows[i][i%d] = math.NaN()
	}
	f := joinTrees(trees)
	var out [walkBlock]float64
	for n := 1; n <= walkBlock; n++ {
		row := rows[n-1]
		f.nodes.leaves(f.roots[:n], row, &out)
		for i, p := range f.roots[:n] {
			if math.Float64bits(out[i]) != math.Float64bits(f.nodes[p:].predict(row)) {
				t.Fatalf("n=%d tree=%d", n, i)
			}
		}
		root := f.roots[n-1]
		f.nodes.leavesRows(root, rows[:n], &out)
		for i, x := range rows[:n] {
			if math.Float64bits(out[i]) != math.Float64bits(f.nodes[root:].predict(x)) {
				t.Fatalf("n=%d row=%d", n, i)
			}
		}
	}
}

func TestForestBinaryMajorityBoundary(t *testing.T) {
	for _, n := range []int{32, 33, 48, 99, 100, 127, 128, 129, 257, 512} {
		for _, positive := range []int{0, n/2 - 1, n / 2, n/2 + 1, n} {
			for _, reverse := range []bool{false, true} {
				trees := make([]forestTree, n)
				for i := range trees {
					index := i
					if reverse {
						index = n - i - 1
					}
					value := 0.
					if index < positive {
						value = 1
					}
					trees[i] = forestTree{{value: value}}
				}
				m := RandomForestClassifier{trees: joinTrees(trees), classes: []int{-5, 93}, nFeature: 1}
				got, err := m.Predict([][]float64{{math.NaN()}})
				want := -5
				if positive > n/2 {
					want = 93
				}
				if err != nil || got[0] != want {
					t.Fatalf("n=%d positives=%d reverse=%t got=%v err=%v", n, positive, reverse, got, err)
				}
			}
		}
	}
}
