package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func TestPackedKNNMatchesExhaustive(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	rng := rand.New(rand.NewPCG(80, 31))
	for _, d := range []int{knnMinPackedFeatures(513), 9, 15, 16, 17, 32, 127, 128} {
		for _, exp := range []int{-479, 0, 479} {
			const n = 513
			x := make([][]float64, n)
			for i := range x {
				x[i] = make([]float64, d)
				for j := range x[i] {
					x[i][j] = math.Ldexp(2*rng.Float64()-1, exp)
				}
				if i > 0 && i%5 == 0 {
					copy(x[i], x[i-1])
				}
			}
			for _, k := range []int{1, 5, 16} {
				cfg := knnConfig{k: k, metric: KNNEuclidean}
				search := newPackedKNNSearch(x, cfg)
				if search == nil {
					t.Fatalf("expected packed search at d=%d scale=2^%d", d, exp)
				}
				var scratch knnScratch
				for i := 0; i < 20; i++ {
					q := slices.Clone(x[i*5])
					if i%2 == 1 {
						for j := range q {
							q[j] = (q[j] + x[n-1-i][j]) / 2
						}
					}
					got := search(q, &scratch)
					want := nearest(x, q, cfg)
					if !slices.Equal(got, want) {
						t.Fatalf("d=%d exp=%d k=%d q=%d: got %v, want %v", d, exp, k, i, got, want)
					}
				}
			}
		}
	}
}

func TestPackedKNNTiesAndFallback(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	x, _ := spatialData(257, 20)
	q := make([]float64, 20)
	x[0], x[1] = slices.Clone(q), slices.Clone(q)
	x[0][0], x[1][0], x[0][1] = 1, 1, math.Ldexp(1, -26)
	cfg := knnConfig{k: 1, metric: KNNEuclidean}
	search := newPackedKNNSearch(x, cfg)
	if search == nil {
		t.Fatal("expected packed search")
	}
	var s knnScratch
	if got := search(q, &s)[0]; got != (neighbour{1, 0}) {
		t.Fatalf("rounded tie: got %v", got)
	}
	// Call the cold fallback concurrently, keeping query scratch private.
	q[0] = math.NaN()
	want := newBallTree(x, ballL2, true).kNN(q, 1)[0]
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			var scratch knnScratch
			g := search(q, &scratch)[0]
			if g.idx != want.idx || math.Float64bits(g.dist) != math.Float64bits(want.dist) {
				t.Errorf("NaN query: got %+v, want %+v", g, want)
			}
		})
	}
	wg.Wait()
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.MaxFloat64, 1000} {
		q[0] = v
		if got, want := search(q, &s), nearest(x, q, cfg); !slices.Equal(got, want) {
			t.Fatalf("query %g: got %v, want %v", v, got, want)
		}
	}
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.MaxFloat64} {
		x[2][4] = v
		if newPackedKNNSearch(x, cfg) != nil {
			t.Fatalf("expected ball tree for training value %g", v)
		}
	}
}

func TestPackedKNNChoosesGeometry(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	for _, tc := range []struct {
		n, d, k int
		shape   string
		want    bool
	}{
		{255, 20, 5, "uniform", false}, {256, 16, 5, "uniform", true},
		{512, 5, 5, "uniform", false}, {512, 8, 5, "uniform", true},
		{512, 15, 5, "uniform", true},
		{4097, 8, 5, "uniform", false}, {4097, 12, 5, "uniform", true},
		{65536, 8, 5, "grid", false}, {65537, 15, 5, "uniform", false}, {4096, 8, 5, "line", false}, {512, 129, 5, "uniform", false},
		{512, 20, 17, "uniform", false}, {4000, 20, 5, "line", false},
		{4000, 64, 5, "line", false}, {4000, 64, 5, "grid", true},
	} {
		x, _ := knnGeometryData(tc.n, tc.d, tc.shape)
		got := newPackedKNNSearch(x, knnConfig{k: tc.k, metric: KNNEuclidean}) != nil
		if got != tc.want {
			t.Errorf("%+v: packed search %v", tc, got)
		}
	}
}

func TestPackedKNNDistanceWeightedRegression(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	x, labels := knnGeometryData(600, 20, "uniform")
	target := make([]float64, len(labels))
	for i, label := range labels {
		target[i] = float64(label)
	}
	x[2] = slices.Clone(x[1])
	model := NewKNNRegressor(WithKNNWeights(KNNDistance))
	if err := model.Fit(x[:500], target[:500]); err != nil {
		t.Fatal(err)
	}
	queries := append([][]float64{x[1]}, x[500:]...)
	got, err := model.Predict(queries)
	if err != nil {
		t.Fatal(err)
	}
	cfg := knnConfig{k: 5, metric: KNNEuclidean, weights: KNNDistance}
	for i, q := range queries {
		nb := nearest(x[:500], q, cfg)
		var scratch knnScratch
		w := knnWeightsInto(nb, KNNDistance, &scratch)
		var sum, weight float64
		for j, n := range nb {
			sum += w[j] * target[n.idx]
			weight += w[j]
		}
		if want := sum / weight; got[i] != want {
			t.Fatalf("row %d: got %g, want %g", i, got[i], want)
		}
	}
}

func TestKNNPackedWordScores(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	rng := rand.New(rand.NewPCG(1234, 97))
	const tiles = 4
	for _, groups := range []int{1, 4, 5, 32} {
		codes := make([]knnWord, tiles*knnTile*groups)
		query := make([]knnWord, groups)
		norms := make([]int32, tiles*knnTile)
		scores := make([]int32, len(norms))
		for g := range groups {
			for lane := range 4 {
				q := rng.IntN(2 * knnZero)
				if g%3 == 0 {
					q = 2*knnZero - 1
				}
				j := lane
				if knnReverseQuery {
					j = 3 - lane
				}
				query[g] |= knnWord(q) << uint(j*knnLaneBits)
				for i := range norms {
					v := rng.IntN(2 * knnZero)
					if i%7 == 0 {
						v = 2*knnZero - 1
					}
					codes[(i/knnTile*groups+g)*knnTile+i%knnTile] |= knnWord(v) << uint(lane*knnLaneBits)
					norms[i] += int32(v * v)
					scores[i] += int32(v*v - 2*v*q)
				}
			}
		}
		for _, score := range scores {
			for _, limit := range []int32{score - 1, score, score + 1} {
				var masks [tiles]uint64
				knnScoreMasks(masks[:], codes, query, norms, limit)
				for i, v := range scores {
					active := masks[i/knnTile]&(1<<uint(4*(i%knnTile))) != 0
					if active != (v <= limit) {
						t.Fatalf("groups=%d row=%d score=%d limit=%d active=%t", groups, i, v, limit, active)
					}
				}
			}
		}
	}
}

func TestPackedKNNProjectionBoundaries(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	x, _ := knnGeometryData(515, 21, "uniform")
	// Unequal coordinate offsets and spreads exercise centering as well as
	// projections near both ends of the training range.
	for _, row := range x {
		for j := range row {
			row[j] = row[j]*float64(1+j%4) + float64(j%3)
		}
	}
	cfg := knnConfig{k: 9, metric: KNNEuclidean}
	search := newPackedKNNSearch(x, cfg)
	if search == nil {
		t.Fatal("expected packed search")
	}
	var scratch knnScratch
	for _, shift := range []float64{-100, -1, -1e-12, 0, 1e-12, 1, 100} {
		for i := 0; i < len(x); i += 19 {
			q := slices.Clone(x[i])
			for j := range q {
				q[j] += shift * float64(1+j%3)
			}
			if got, want := search(q, &scratch), nearest(x, q, cfg); !slices.Equal(got, want) {
				t.Fatalf("shift %g row %d: got %v, want %v", shift, i, got, want)
			}
		}
	}
}
