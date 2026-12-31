package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"
)

// Duplicate bootstrap draws must preserve their incoming order. In
// particular, the regression sweep sums targets in this order.
func TestForestRanksMatchFloatRadix(t *testing.T) {
	rng := rand.New(rand.NewPCG(92, 45))
	for _, n := range []int{32, 33, 255, 256, 257, 4096, 65536} {
		x := make([][]float64, n)
		for i := range x {
			x[i] = []float64{float64(n - i), float64(i % 13), math.Copysign(0, float64(i%2)-.5), float64(i%7) * 1e-8}
		}
		ranks := makeForestRanks(x, 30, 2)
		if ranks == nil {
			t.Fatalf("missing rank table for %d samples", n)
		}
		sample := make([]int, n)
		bx := make([][]float64, n)
		order := rng.Perm(n)
		for i := range sample {
			sample[i] = rng.IntN(n)
			bx[i] = x[sample[i]]
		}
		b := cartBuilder{x: bx, sample: sample, radixKeys: make([]uint64, n), radixTmpI: make([]int, n), radixTmpK: make([]uint64, n), keyByID: make([]float64, n)}
		for f := range x[0] {
			for _, size := range []int{n, n / 2, 31} {
				got, want := slices.Clone(order[:size]), slices.Clone(order[:size])
				b.ranks = nil
				b.radixByFeature(want, f)
				b.ranks = ranks
				b.radixByFeature(got, f)
				if !slices.Equal(got, want) {
					t.Fatalf("n=%d size=%d feature=%d: order differs", n, size, f)
				}
			}
		}
	}
}

func TestForestRanksFallback(t *testing.T) {
	for _, n := range []int{31, 65537} {
		x := make([][]float64, n)
		x[0] = []float64{1}
		if makeForestRanks(x, 20, 1) != nil {
			t.Fatalf("expected fallback at n=%d", n)
		}
	}
}

// Check contributions, ties and the packed representation independently
// of Predict. A partial batch and a NaN query exercise both tail handling
// and the rule that a failed <= comparison follows the right child.
func TestGBMShallowMatchesTraversal(t *testing.T) {
	const n, d = 1061, 12
	x, _, y := synthFitData(n, d, 3)
	for i, row := range x {
		row[0] = math.Round(4 * row[0])
		if i%7 == 0 {
			copy(row, x[0])
		}
	}
	for _, hist := range []int{0, 32} {
		for _, frac := range []float64{1, .64} {
			cfg := defaultGBMConfig()
			cfg.histBins = hist
			cfg.minSamplesLeaf = 11
			b := newGBMGrower(cfg, x, n, d)
			trees := make([]*gbmTree, 11)
			r := rand.New(rand.NewPCG(9, 43))
			for j := range trees {
				ids := r.Perm(n)[:int(frac*n)]
				tree := b.grow(y, ids)
				if len(ids) == n {
					for i, v := range b.lastContrib() {
						if v != tree.root.predict(x[i]) {
							t.Fatalf("hist=%d row=%d leaf contribution", hist, i)
						}
					}
				}
				trees[j] = tree
				for i := range y {
					y[i] = .75*y[i] + .1*x[i][j%d]
				}
			}
			packed := packGBM(trees, 3, d)
			queries := slices.Clone(x)
			queries[0] = slices.Repeat([]float64{math.NaN()}, d)
			if !trees[0].root.leaf {
				root := trees[0].root
				queries[1] = slices.Clone(x[1])
				queries[1][root.feature] = root.threshold
			}
			for _, size := range []int{0, 1, 3, 4, 5, 31, n} {
				got := gbmPredictSum(.325, .09, nil, packed, queries[:size])
				for i, row := range queries[:size] {
					want := .325
					for _, tree := range trees {
						want += .09 * tree.root.predict(row)
					}
					if math.Float64bits(got[i]) != math.Float64bits(want) {
						t.Fatalf("hist=%d frac=%g size=%d row=%d got %g want %g", hist, frac, size, i, got[i], want)
					}
				}
			}
		}
	}
}

func TestGBMSplitTieOrder(t *testing.T) {
	const n, d = 1024, 24
	x := make([][]float64, n)
	y := make([]float64, n)
	for i := range x {
		x[i] = make([]float64, d)
		x[i][1], x[i][d-1] = float64(i), float64(i)
		if i >= n/2 {
			y[i] = 1
		}
	}
	root := newGBMBuilder(x, n, d, 3, 1).grow(y, allIndices(n)).root
	if root.leaf || root.feature != 1 || root.threshold != 511.5 {
		t.Fatalf("unexpected root %+v", root)
	}
}

// Compare both forest layouts to the original sample-by-sample CART walk
// and vote, including a partial final block, repeated values and NaNs.
func TestForestBatchOrder(t *testing.T) {
	const n, d = 513, 7
	x, y, z := synthFitData(n, d, 5)
	for i, row := range x {
		row[0] = math.Round(5 * row[0])
		y[i] = 3*y[i] - 8
	}
	for _, features := range []int{2, d} {
		opts := []ForestOption{WithSeed(73), WithMaxFeatures(features), WithNumTrees(19), WithForestMaxDepth(9)}
		cls, reg := NewRandomForestClassifier(opts...), NewRandomForestRegressor(opts...)
		if err := cls.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := reg.Fit(x, z); err != nil {
			t.Fatal(err)
		}
		queries := slices.Clone(x)
		queries[n-1] = slices.Repeat([]float64{math.NaN()}, d)
		for _, size := range []int{1, 2, 3, 4, 5, 31, 32, 33, n} {
			labels, err := cls.Predict(queries[:size])
			if err != nil {
				t.Fatal(err)
			}
			preds, err := reg.Predict(queries[:size])
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range queries[:size] {
				votes := make([]int, len(cls.classes))
				var sum float64
				for _, tree := range cls.trees.roots {
					votes[int(cls.trees.nodes[tree:].predict(row))]++
				}
				for _, tree := range reg.trees.roots {
					sum += reg.trees.nodes[tree:].predict(row)
				}
				if labels[i] != cls.classes[mostVotes(votes)] || preds[i] != sum/float64(len(reg.trees.roots)) {
					t.Fatalf("features=%d size=%d row=%d", features, size, i)
				}
			}
		}
	}
}

func TestHistogramBinsMatchSearch(t *testing.T) {
	for _, n := range []int{31, 511, 512, 513, 4097} {
		x, _, _ := synthFitData(n, 20, 3)
		for i, row := range x {
			row[0] = float64(i % 13)
			row[1] = math.Copysign(0, float64(i%2)-.5)
			row[2] = 17
		}
		for _, bins := range []int{2, 33, 255} {
			b := newHistBuilder(x, n, 20, 3, 1, bins)
			for i, row := range x {
				for j, v := range row {
					if got, want := int(b.binned[i*20+j]), sort.SearchFloat64s(b.edges[j], v); got != want {
						t.Fatalf("n%d bins%d i%d j%d got %d want %d", n, bins, i, j, got, want)
					}
				}
			}
		}
	}
}

func TestGBMZeroWidth(t *testing.T) {
	x := [][]float64{{}, {}}
	if err := NewGradientBoostingRegressor().Fit(x, []float64{1, 2}); err == nil {
		t.Fatal("empty features accepted")
	}
	if err := NewGradientBoostingClassifier().Fit(x, []int{0, 1}); err == nil {
		t.Fatal("empty features accepted")
	}
	m := NewGradientBoostingRegressor(WithGBMNEstimators(0))
	if err := m.Fit(x, []float64{1, 2}); err != nil {
		t.Fatal(err)
	}
	if p, err := m.Predict(x); err != nil || !slices.Equal(p, []float64{1.5, 1.5}) {
		t.Fatalf("constant model got %v / %v", p, err)
	}
}
