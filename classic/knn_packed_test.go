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
	for _, d := range []int{knnMinPackedFeatures(513), 9, 15, 16, 17, 32, 127, 128, 129, 257, 784, 1024} {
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
					got := search.nearest(q, &scratch)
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
	if got := search.nearest(q, &s)[0]; got != (neighbour{1, 0}) {
		t.Fatalf("rounded tie: got %v", got)
	}
	// Call the cold fallback concurrently, keeping query scratch private.
	q[0] = math.NaN()
	want := newBallTree(x, ballL2, true).kNN(q, 1)[0]
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			var scratch knnScratch
			g := search.nearest(q, &scratch)[0]
			if g.idx != want.idx || math.Float64bits(g.dist) != math.Float64bits(want.dist) {
				t.Errorf("NaN query: got %+v, want %+v", g, want)
			}
		})
	}
	wg.Wait()
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.MaxFloat64, 1000} {
		q[0] = v
		if got, want := search.nearest(q, &s), nearest(x, q, cfg); !slices.Equal(got, want) {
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
		{65536, 8, 5, "grid", false}, {65537, 15, 5, "uniform", false}, {4096, 8, 5, "line", false}, {512, 129, 5, "uniform", true}, {512, 1024, 5, "uniform", true}, {512, 1025, 5, "uniform", false},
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
	x, labels := knnGeometryData(613, 20, "uniform")
	target := make([]float64, len(labels))
	for i, label := range labels {
		target[i] = float64(label)
	}
	x[2] = slices.Clone(x[1])
	model := NewKNNRegressor(WithKNNWeights(KNNDistance))
	if err := model.Fit(x[:513], target[:513]); err != nil {
		t.Fatal(err)
	}
	queries := append([][]float64{x[1]}, x[513:]...)
	got, err := model.Predict(queries)
	if err != nil {
		t.Fatal(err)
	}
	cfg := knnConfig{k: 5, metric: KNNEuclidean, weights: KNNDistance}
	for i, q := range queries {
		nb := nearest(x[:513], q, cfg)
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
		var mins [knnTile]int32
		block := make([]int32, len(scores)+2)
		block[0], block[len(block)-1] = math.MinInt32, math.MaxInt32
		knnBlockScores(block[1:len(block)-1], codes, query, norms, &mins)
		if block[0] != math.MinInt32 || block[len(block)-1] != math.MaxInt32 || !slices.Equal(block[1:len(block)-1], scores) {
			t.Fatalf("groups=%d block scores differ", groups)
		}
		for lane, got := range mins {
			want := scores[lane]
			for i := lane + knnTile; i < len(scores); i += knnTile {
				want = min(want, scores[i])
			}
			if got != want {
				t.Fatalf("groups=%d lane=%d got %d want %d", groups, lane, got, want)
			}
		}
		for _, score := range scores {
			for _, limit := range []int32{score - 1, score, score + 1} {
				var masks [tiles]uint64
				knnScoreMasks(masks[:], codes, query, norms, limit)
				var fromBlock [tiles]uint64
				knnBlockMasks(fromBlock[:], scores, limit)
				if fromBlock != masks {
					t.Fatalf("groups=%d limit=%d block mask mismatch", groups, limit)
				}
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
			if got, want := search.nearest(q, &scratch), nearest(x, q, cfg); !slices.Equal(got, want) {
				t.Fatalf("shift %g row %d: got %v, want %v", shift, i, got, want)
			}
		}
	}
}

func TestKNNSeedBlockRanks(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	var scratch knnScratch
	for _, shape := range []string{"uniform", "blobs", "grid"} {
		for _, n := range []int{512, 1027, 4096, 4111, 8193} {
			x, _ := knnGeometryData(n+4, 33, shape)
			// Match across separate tiles and at the unpadded end of the data.
			for i := 0; i < n; i += 127 {
				x[i] = x[n-1]
			}
			for _, k := range []int{1, 5, 16} {
				cfg := knnConfig{k: k, metric: KNNEuclidean}
				search := newPackedKNNSearch(x[:n], cfg)
				if search == nil {
					t.Fatalf("no index n=%d shape=%s", n, shape)
				}
				for i, q := range x[n-1:] {
					got, want := search.nearest(q, &scratch), nearest(x[:n], q, cfg)
					if !slices.Equal(got, want) {
						t.Fatalf("shape=%s n=%d k=%d q=%d got %v want %v", shape, n, k, i, got, want)
					}
				}
			}
		}
	}
}

func TestKNNSeedBlockRoundedTie(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	x, _ := knnGeometryData(4111, 64, "uniform")
	q := make([]float64, 64)
	x[0], x[1] = slices.Clone(q), slices.Clone(q)
	x[0][0], x[1][0], x[0][1] = 1, 1, math.Ldexp(1, -26)
	var s knnScratch
	search := newPackedKNNSearch(x, knnConfig{k: 1, metric: KNNEuclidean})
	if got := search.nearest(q, &s)[0]; got != (neighbour{1, 0}) {
		t.Fatalf("rounded tie %v", got)
	}
	if len(s.packedScores) == 0 {
		t.Fatal("did not exercise block search")
	}
}

func TestKNNTrainingCodes(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed k-NN scoring")
	}
	// Exercise ties-to-even and both sides of each half-integer.
	for i := 1 - knnZero; i < knnZero-1; i++ {
		x := float64(i) + .5
		for _, v := range []float64{math.Nextafter(x, math.Inf(-1)), x, math.Nextafter(x, math.Inf(1))} {
			b, e := packedCoordinate(v, 0, 1)
			want, err := knnByte(v)
			if b != knnWord(want) || e != err {
				t.Fatalf("v=%.17g got (%d,%g) want (%d,%g)", v, b, e, want, err)
			}
		}
	}
	for _, d := range []int{4, 7, 8, 13, 15, 16, 17, 20, 31, 32, 63, 64, 65, 127, 128, 129, 255, 512, 784, 1024} {
		x, _ := knnGeometryData(515, d, "uniform")
		for i, row := range x {
			for j := range row {
				row[j] = 2*row[j] - 1
				if i == 0 {
					row[j] = -1
				}
				if i == 1 {
					row[j] = 1
				}
				if i == 2 {
					row[j] = (float64(j%16) - 7.5) / float64(knnZero-1)
				}
			}
		}
		p := buildPackedIndex(x, 1)
		if p == nil {
			t.Fatalf("no index d=%d", d)
		}
		maxError := 0.
		for pos, id := range p.order {
			var norm int32
			var errSq, projection float64
			for j, v := range x[id] {
				delta := v - p.center[j]
				projection += delta * p.direction[j]
				want, e := knnByte(delta * p.scale)
				word := p.codes[(pos/knnTile*p.groups+j/4)*knnTile+pos%knnTile]
				got := byte(word >> uint(j%4*knnLaneBits))
				if got != want {
					t.Fatalf("d=%d id=%d j=%d got %d want %d", d, id, j, got, want)
				}
				norm += int32(want) * int32(want)
				errSq += e * e
			}
			if p.norms[pos] != norm {
				t.Fatalf("norm d=%d id=%d got %d want %d", d, id, p.norms[pos], norm)
			}
			if diff := math.Abs((knnProjectRow(x[id], p.center, p.direction) - projection) * p.scale); !(diff < pruneSlack) {
				t.Fatalf("projection d=%d id=%d delta=%g", d, id, diff)
			}
			maxError = max(maxError, math.Sqrt(errSq))
		}
		if !(math.Abs(p.maxError-maxError) < 1e-12) {
			t.Fatalf("d=%d residual got %g want %g", d, p.maxError, maxError)
		}
	}
}

func TestKNNRangeNonfinite(t *testing.T) {
	for _, d := range []int{7, 8, 15, 16, 17, 64, 127, 128} {
		x, _ := knnGeometryData(37, d, "uniform")
		for j := range d {
			saved := x[18][j]
			for _, v := range []float64{math.NaN(), math.Inf(-1), math.Inf(1)} {
				x[18][j] = v
				if _, _, _, ok := knnEncodingRange(x, 1); ok {
					t.Fatalf("accepted nonfinite coordinate d=%d j=%d", d, j)
				}
			}
			x[18][j] = saved
		}
	}
}

func TestKNNWideBatchOutputs(t *testing.T) {
	const n = 1043
	x, y := knnGeometryData(n+71, 129, "uniform")
	train, queries := x[:n], x[n:]
	// Include exact ties and an outlier that rejects a shared scan.
	train[1], train[16], train[n-1] = queries[0], queries[0], queries[0]
	queries[13][0] = 1e6
	target := make([]float64, n)
	for i := range target {
		target[i] = float64(i%29) - 13.5
	}
	opts := []KNNOption{WithKNNWeights(KNNDistance), WithKNNK(7)}
	c, r := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
	if err := c.Fit(train, y[:n]); err != nil {
		t.Fatal(err)
	}
	if err := r.Fit(train, target); err != nil {
		t.Fatal(err)
	}
	for _, count := range []int{1, 2, 3, 4, 5, 71} {
		q := queries[:count]
		labels, err := c.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		probs, err := c.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		values, err := r.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range q {
			nb := nearest(train, row, c.cfg)
			weights := knnWeightsInto(nb, KNNDistance, &knnScratch{})
			scores := make([]float64, len(c.classes))
			var sum, total float64
			for j, pt := range nb {
				scores[c.yi[pt.idx]] += weights[j]
				sum += weights[j] * target[pt.idx]
				total += weights[j]
			}
			best := slices.Index(scores, slices.Max(scores))
			var norm float64
			for _, v := range scores {
				norm += v
			}
			for j := range scores {
				scores[j] /= norm
			}
			if labels[i] != c.classes[best] || values[i] != sum/total || !slices.Equal(probs[i], scores) {
				t.Fatalf("count=%d row=%d", count, i)
			}
		}
	}
	// Re-fitting onto a different geometry must release the packed index.
	if err := c.Fit(train[:20], y[:20]); err != nil || c.packed != nil {
		t.Fatalf("refit: %v", err)
	}
	if newPackedIndex(train) != nil {
		t.Fatal("DBSCAN must retain its radius buffer limit")
	}
}
