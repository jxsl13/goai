package classic

import (
	"math"
	"slices"
	"testing"
)

func TestKNNRankAgainstSort(t *testing.T) {
	var scratch knnScratch
	for _, n := range []int{16, 257, 513} {
		for _, d := range []int{6, 7, 20, 63, 256} {
			x, _ := knnGeometryData(n+20, d, "uniform")
			for i := 0; i < n; i += 11 {
				x[i] = x[0]
			}
			queries := append(x[n:], x[0], make([]float64, d), make([]float64, d))
			queries[len(queries)-2][0] = 100
			queries[len(queries)-1][0] = 1e20
			for _, k := range []int{1, min(n, 13), min(n, 64), n} {
				cfg := knnConfig{k: k, metric: KNNManhattan}
				search := newKNNSearch(x[:n], cfg).search
				for i, q := range queries {
					got, want := search(q, &scratch), nearest(x[:n], q, cfg)
					if !slices.Equal(got, want) {
						t.Fatalf("n=%d d=%d k=%d query=%d ranking differs", n, d, k, i)
					}
				}
			}
		}
	}
}

func TestKNNSparseVoting(t *testing.T) {
	x, y := knnGeometryData(300, 9, "uniform")
	for i := range y {
		y[i] = 300 - i
	}
	x[1], x[2] = x[0], x[0]
	y[1] = y[2]
	for _, weights := range []KNNWeights{KNNDistance, KNNUniform} {
		m := NewKNNClassifier(WithKNNMetric(KNNManhattan), WithKNNWeights(weights), WithKNNK(7))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		proba, err := m.PredictProba(x)
		if err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range proba {
			var sum float64
			for _, v := range p {
				sum += v
			}
			if cap(p) != len(p) || math.Abs(sum-1) > 1e-14 || pred[i] != m.classes[slices.Index(p, slices.Max(p))] {
				t.Fatalf("incorrect row %d", i)
			}
		}
		if weights == KNNDistance && (pred[0] != y[2] || proba[0][m.yi[2]] != 2.0/3) {
			t.Fatal("duplicate vote mismatch")
		}
	}
}

func TestKNNManhattanRegression(t *testing.T) {
	x, _ := knnGeometryData(500, 17, "uniform")
	y := make([]float64, 400)
	for i := range y {
		y[i] = math.Sin(float64(i))
	}
	x[0], x[1] = x[400], x[400]
	m := NewKNNRegressor(WithKNNMetric(KNNManhattan), WithKNNWeights(KNNDistance))
	if err := m.Fit(x[:400], y); err != nil {
		t.Fatal(err)
	}
	pred, err := m.Predict(x[400:])
	if err != nil {
		t.Fatal(err)
	}
	for i, q := range x[400:] {
		nb := nearest(x[:400], q, m.cfg)
		weights := knnWeightsInto(nb, KNNDistance, new(knnScratch))
		var num, den float64
		for j, n := range nb {
			num += weights[j] * y[n.idx]
			den += weights[j]
		}
		if pred[i] != num/den {
			t.Fatalf("row %d got %g want %g", i, pred[i], num/den)
		}
	}
}
