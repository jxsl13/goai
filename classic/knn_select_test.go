package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestKNNPartitionNeighbors(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	for _, n := range []int{24, 25, 26, 81, 128, 513} {
		for shape := range 5 {
			a := make([]neighbour, n)
			for i := range a {
				v := float64(rng.IntN(10))
				switch shape {
				case 0:
					v = float64(i)
				case 1:
					v = float64(n - i)
				case 2:
					v = math.Inf(1)
				case 3:
					v = float64(min(i, n-i))
				}
				a[i] = neighbour{v, i}
			}
			want := slices.Clone(a)
			slices.SortFunc(want, compareNeighbors)
			for k := 1; k <= n; k++ {
				got := slices.Clone(a)
				partitionNeighbors(got, k)
				slices.SortFunc(got[:k], compareNeighbors)
				if !slices.Equal(got[:k], want[:k]) {
					t.Fatalf("shape=%d n=%d k=%d", shape, n, k)
				}
			}
		}
	}
}

func TestKNNLargeUniformVotes(t *testing.T) {
	x, y := knnGeometryData(1100, 8, "grid")
	train, q := x[:1024], x[1024:]
	for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
		for _, k := range []int{127, 128, 257, 1023, 1024} {
			m := NewKNNClassifier(WithKNNMetric(metric), WithKNNK(k))
			if err := m.Fit(train, y[:1024]); err != nil {
				t.Fatal(err)
			}
			labels, err := m.Predict(q)
			if err != nil {
				t.Fatal(err)
			}
			probs, err := m.PredictProba(q)
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q {
				counts := make([]float64, len(m.classes))
				for _, nb := range nearest(train, row, m.cfg) {
					counts[m.yi[nb.idx]]++
				}
				for j := range counts {
					counts[j] /= float64(k)
				}
				if !slices.Equal(probs[i], counts) || labels[i] != m.classes[slices.Index(counts, slices.Max(counts))] {
					t.Fatalf("metric=%v k=%d query=%d", metric, k, i)
				}
			}
		}
	}
}

func TestKNNLargeUnorderedFallback(t *testing.T) {
	x, _ := knnGeometryData(513, 6, "uniform")
	cfg := knnConfig{k: 128}
	search := newKNNClassifierSearch(x, cfg).search
	ref := newKNNSearch(x, cfg).search
	q := []float64{math.NaN(), 0, 1, 2, 3, 4}
	got, want := search(q, new(knnScratch)), ref(q, new(knnScratch))
	for i, v := range want {
		if got[i].idx != v.idx {
			t.Fatal("unordered neighbor set changed")
		}
	}
}
