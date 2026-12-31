package classic

import (
	"math"
	"slices"
	"sync"
	"testing"
)

func TestKDExactRanks(t *testing.T) {
	for d := 1; d <= 5; d++ {
		for _, shape := range []string{"uniform", "line", "grid", "blobs"} {
			x, _ := knnGeometryData(529, d, shape)
			for i := range 513 {
				if i%11 == 0 {
					x[i] = x[0]
				}
			}
			queries := append(x[513:], x[0], make([]float64, d))
			for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
				var scratch knnScratch
				for _, k := range []int{1, 5, 12, 13, 64} {
					cfg := knnConfig{k: k, metric: metric}
					search := newKDSearch(x[:513], cfg)
					for i, q := range queries {
						got, want := search(q, &scratch), nearest(x[:513], q, cfg)
						if !slices.Equal(got, want) {
							t.Fatalf("d=%d shape=%s metric=%v k=%d query=%d\ngot %v\nwant %v", d, shape, metric, k, i, got, want)
						}
					}
				}
			}
		}
	}
}

func TestKDExtremeDistances(t *testing.T) {
	for d := 1; d <= 5; d++ {
		for _, exp := range []int{-1070, -537, -480, 0, 510, 1020} {
			x, _ := knnGeometryData(259, d, "uniform")
			for i, row := range x {
				for j, v := range row {
					row[j] = math.Ldexp(2*v-1, exp)
				}
				if i%7 == 1 {
					x[i] = x[0]
				}
			}
			if exp == 0 {
				x[0] = make([]float64, d)
				x[1] = make([]float64, d)
				x[0][0], x[1][0] = 1, -1
				if d > 1 {
					x[0][1] = math.Ldexp(1, -26)
				}
				for i := 2; i < 257; i++ {
					x[i] = make([]float64, d)
					x[i][0] = float64(i)
				}
			}
			if exp == 1020 {
				x[0][0] = math.MaxFloat64
				x[2][0] = -math.MaxFloat64
			}
			for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
				for _, k := range []int{1, 7, 32} {
					cfg := knnConfig{k: k, metric: metric}
					search := newKDSearch(x[:257], cfg)
					for _, v := range []float64{0, x[258][0], math.MaxFloat64, math.Inf(1), math.Inf(-1)} {
						q := make([]float64, d)
						q[0] = v
						got, want := search(q, &knnScratch{}), nearest(x[:257], q, cfg)
						if !slices.Equal(got, want) {
							t.Fatalf("d=%d exp=%d metric=%v k=%d q=%g\ngot %v\nwant %v", d, exp, metric, k, v, got, want)
						}
					}
				}
			}
		}
	}
}

func TestKDFallback(t *testing.T) {
	for _, d := range []int{1, 3, 5} {
		x, _ := knnGeometryData(300, d, "uniform")
		cfg := knnConfig{k: 7, metric: KNNEuclidean}
		query := make([]float64, d)
		query[0] = math.NaN()
		search := newKDSearch(x, cfg)
		want := newBallTree(x, ballL2, true).kNN(query, cfg.k)
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				got := search(query, &knnScratch{})
				if !slices.EqualFunc(got, want, func(a, b neighbour) bool {
					return a.idx == b.idx && math.Float64bits(a.dist) == math.Float64bits(b.dist)
				}) {
					t.Errorf("d=%d fallback mismatch", d)
				}
			})
		}
		wg.Wait()
		x[7][0] = math.Inf(1)
		if newKDSearch(x, cfg) != nil {
			t.Fatal("indexed nonfinite input")
		}
	}
}

func TestKDWeightedOutputs(t *testing.T) {
	for _, d := range []int{1, 2, 3, 4, 5} {
		x, y := knnGeometryData(2200, d, "uniform")
		for i := 1; i < 20; i++ {
			x[i] = x[0]
		}
		queries := append(x[2170:], x[0])
		x, y = x[:2170], y[:2170]
		targets := make([]float64, len(y))
		for i := range targets {
			targets[i] = float64(i%13) - 5.25
		}
		for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
			opts := []KNNOption{WithKNNMetric(metric), WithKNNWeights(KNNDistance), WithKNNK(7)}
			c, r := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
			if err := c.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			if err := r.Fit(x, targets); err != nil {
				t.Fatal(err)
			}
			proba, err := c.PredictProba(queries)
			if err != nil {
				t.Fatal(err)
			}
			pred, err := r.Predict(queries)
			if err != nil {
				t.Fatal(err)
			}
			exhaustive := func(q []float64, _ *knnScratch) []neighbour { return nearest(x, q, c.cfg) }
			c.search, r.search = exhaustive, exhaustive
			wantP, err := c.PredictProba(queries)
			if err != nil {
				t.Fatal(err)
			}
			wantR, err := r.Predict(queries)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(pred, wantR) || !slices.EqualFunc(proba, wantP, slices.Equal[[]float64]) {
				t.Fatalf("weighted output mismatch d=%d metric=%v", d, metric)
			}
		}
	}
}

func TestKDSkewedLeaves(t *testing.T) {
	for d := 1; d <= 5; d++ {
		x := make([][]float64, 1025)
		for i := range x {
			x[i] = make([]float64, d)
			if i < 128 {
				x[i][0] = math.Ldexp(1, 8*i-500)
			}
		}
		for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
			cfg := knnConfig{k: 13, metric: metric}
			search := newKDSearch(x, cfg)
			for _, q := range [][]float64{x[0], x[80], x[127], x[1024]} {
				got, want := search(q, &knnScratch{}), nearest(x, q, cfg)
				if !slices.Equal(got, want) {
					t.Fatalf("d=%d metric=%v q=%g", d, metric, q)
				}
			}
		}
	}
}
