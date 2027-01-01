package classic

import (
	"math"
	"slices"
	"testing"
)

func TestLineNeighborsAndWindows(t *testing.T) {
	var scratch knnScratch
	for _, n := range []int{17, 127, 128, 513} {
		for _, exp := range []int{-540, 0, 510, 1010} {
			x, _ := knnGeometryData(n, 1, "uniform")
			for i, r := range x {
				if i%3 != 0 {
					r[0] = float64((i % 13) - 6)
				} else {
					r[0] = r[0]*2 - 1
				}
				r[0] = math.Ldexp(r[0], exp)
			}
			for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
				for _, k := range []int{1, 5, 11, 12, 17, min(65, n), n - 1, n} {
					cfg := knnConfig{k: k, metric: metric, weights: KNNUniform}
					index := newKNNClassifierSearch(x, cfg)
					ranked := newKNNSearch(x, cfg)
					for _, v := range []float64{-7, -2, -.5, 0, .25, .5, 1, 7, math.Inf(1)} {
						q := []float64{math.Ldexp(v, exp)}
						want := nearest(x, q, cfg)
						if got := ranked.search(q, &scratch); !slices.Equal(got, want) {
							t.Fatalf("rank n=%d k=%d metric=%v q=%g exp=%d", n, k, metric, q[0], exp)
						}
						got := index.search(q, &scratch)
						indices := func(rows []neighbour) []int {
							ids := make([]int, len(rows))
							for i, r := range rows {
								ids[i] = r.idx
							}
							slices.Sort(ids)
							return ids
						}
						if !slices.Equal(indices(got), indices(want)) {
							t.Fatalf("vote n=%d k=%d metric=%v q=%g exp=%d", n, k, metric, q[0], exp)
						}
					}
				}
			}
		}
	}
}

func TestLineRepeatedVotes(t *testing.T) {
	x, y := knnGeometryData(1024, 1, "uniform")
	for i, r := range x {
		r[0] = float64(i % 4)
		y[i] = (i / 4) % 7
	}
	for _, k := range []int{1, 13, 129, 513} {
		m := NewKNNClassifier(WithKNNK(k))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		queries := [][]float64{{0}, {.5}, {1.25}, {2.5}, {3.25}}
		got, err := m.PredictProba(queries)
		if err != nil {
			t.Fatal(err)
		}
		for i, q := range queries {
			want := make([]float64, 7)
			for _, p := range nearest(x, q, m.cfg) {
				want[y[p.idx]]++
			}
			for j := range want {
				want[j] /= float64(k)
			}
			if !slices.Equal(got[i], want) {
				t.Fatalf("k=%d q=%v got %v want %v", k, q, got[i], want)
			}
		}
	}
}
