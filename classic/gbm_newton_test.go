package classic

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

// Use Newton leaf updates for binary classification with histogram splits.
func ExampleWithGBMNewtonLeaves() {
	m := NewGradientBoostingClassifier(WithGBMHistogram(32), WithGBMNewtonLeaves(), WithGBMNEstimators(10))
	x := [][]float64{{-2}, {-1}, {1}, {2}}
	if err := m.Fit(x, []int{0, 0, 1, 1}); err != nil {
		panic(err)
	}
	labels, err := m.Predict([][]float64{{-1.5}, {1.5}})
	if err != nil {
		panic(err)
	}
	fmt.Println(labels)
	// Output: [0 1]
}

func TestGBMNewtonLeaf(t *testing.T) {
	for _, tc := range []struct {
		resid []float64
		want  float64
	}{
		{[]float64{0, 0}, 0}, {[]float64{1, 1}, 4}, {[]float64{-1, 0}, -4}, {[]float64{.5, -.5}, 0},
		{[]float64{.25, .25}, 4.0 / 3}, {[]float64{-.5, -.5}, -2}, {[]float64{-.99, -.98}, -4},
	} {
		if got := gbmNewtonLeaf(tc.resid, []int{0, 1}); math.Abs(got-tc.want) > 1e-14 || math.IsNaN(got) {
			t.Fatalf("residual %v got %g want %g", tc.resid, got, tc.want)
		}
	}
}

func TestGBMNewtonPredictions(t *testing.T) {
	for _, bins := range []int{0, 8, 255} {
		x := [][]float64{{-1}, {-1}, {-1}, {1}, {1}, {1}}
		y := []int{0, 0, 0, 1, 1, 1}
		for _, rounds := range []int{0, 1, 2, 10} {
			m := NewGradientBoostingClassifier(WithGBMNewtonLeaves(), WithGBMHistogram(bins), WithGBMMaxDepth(1), WithGBMLearningRate(.25), WithGBMNEstimators(rounds))
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			prob, err := m.PredictProba(x)
			if err != nil {
				t.Fatal(err)
			}
			score := 0.
			for range rounds {
				p := sigmoid(score)
				score += .25 * (1 - p) / (p * (1 - p))
			}
			for i, v := range prob {
				want := sigmoid(score)
				if y[i] == 0 {
					want = 1 - want
				}
				if !(math.Abs(v-want) < 1e-13) {
					t.Fatalf("bins=%d rounds=%d row=%d got %g want %g", bins, rounds, i, v, want)
				}
			}
			if !(math.Abs(m.trainLoss[rounds]+math.Log(sigmoid(score))) < 1e-12) {
				t.Fatal("loss does not match predictions")
			}
		}
	}
}

// Recompute a leaf update from the sampled rows routed through the tree.
// This catches accidental inclusion of out-of-bag rows in either builder.
func TestGBMNewtonSamples(t *testing.T) {
	x, y, target := ensembleFixture(401, 9)
	for _, bins := range []int{0, 17, 255} {
		opts := []GBMOption{WithGBMHistogram(bins), WithGBMMaxDepth(4), WithGBMNEstimators(4)}
		base, alt := NewGradientBoostingRegressor(opts...), NewGradientBoostingRegressor(append(opts, WithGBMNewtonLeaves())...)
		if err := base.Fit(x, target); err != nil {
			t.Fatal(err)
		}
		if err := alt.Fit(x, target); err != nil {
			t.Fatal(err)
		}
		a, _ := base.Predict(x)
		b, _ := alt.Predict(x)
		if !slices.Equal(a, b) {
			t.Fatal("regression changed")
		}
		cfg := defaultGBMConfig()
		cfg.histBins, cfg.newton, cfg.maxDepth = bins, true, 4
		grower := newGBMGrower(cfg, x, len(x), 9)
		residual := make([]float64, len(y))
		for i, v := range y {
			residual[i] = float64(v) - sigmoid(target[i])
		}
		for _, n := range []int{173, 401} {
			ids := allIndices(n)
			tree := grower.grow(residual, ids)
			totals := map[*gbmNode][2]float64{}
			for _, i := range ids {
				node := tree.root
				for !node.leaf {
					if x[i][node.feature] <= node.threshold {
						node = node.left
					} else {
						node = node.right
					}
				}
				v := totals[node]
				p := sigmoid(target[i])
				v[0] += residual[i]
				v[1] += p * (1 - p)
				totals[node] = v
				if n == len(x) && grower.lastContrib()[i] != node.value {
					t.Fatal("stale contribution")
				}
			}
			for node, v := range totals {
				want := max(-4., min(4., v[0]/v[1]))
				if !(math.Abs(node.value-want) < 1e-12) {
					t.Fatalf("bins=%d n=%d got %g want %g", bins, n, node.value, want)
				}
			}
		}
	}
}
