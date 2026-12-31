package classic

import (
	"math"
	"slices"
	"sync"
	"testing"
)

func regionRows(n, d, groups int) [][]float64 {
	x, _ := knnGeometryData(n, d, "uniform")
	for i, row := range x {
		for j, v := range row {
			row[j] = float64(i%groups) + v*.02
		}
	}
	return x
}

func TestKNNRegionRanks(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	for _, tc := range []struct{ n, d, g int }{{512, 16, 2}, {1031, 33, 3}, {1024, 64, 8}, {2049, 128, 2}, {1025, 257, 5}, {8205, 20, 2}} {
		x := regionRows(tc.n, tc.d, tc.g)
		for _, k := range []int{1, 5, 16} {
			cfg := knnConfig{k: k, metric: KNNEuclidean}
			p := newPackedKNNSearch(x, cfg)
			if p == nil || len(p.regions) != tc.g {
				t.Fatalf("missing regions for %v", tc)
			}
			var s knnScratch
			for _, v := range []float64{.01, .04, .5, .511, 1.005, 2.1, 1000, 1e100, math.Inf(1)} {
				q := make([]float64, tc.d)
				for j := range q {
					q[j] = v + .001*float64(j%3)
				}
				got, want := p.nearest(q, &s), nearest(x, q, cfg)
				if !slices.Equal(got, want) {
					t.Fatalf("%v k=%d q=%g got %v want %v", tc, k, v, got, want)
				}
			}
		}
	}
}

func TestKNNRegionTies(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	x := regionRows(1025, 32, 2)
	// Lower-index ties live in the second region. The final row is
	// in the first region's partial tile.
	for i := range x {
		for j := range x[i] {
			shift := .01
			if i < 32 || i == len(x)-1 {
				shift = 0
			}
			if i%2 == 0 {
				x[i][j] = 1 + shift
			} else {
				x[i][j] = -1 - shift
			}
		}
	}
	q := make([]float64, 32)
	for _, k := range []int{1, 7, 16} {
		cfg := knnConfig{k: k, metric: KNNEuclidean}
		p := newPackedKNNSearch(x, cfg)
		if p == nil || len(p.regions) != 2 {
			t.Fatal("expected two regions")
		}
		want := nearest(x, q, cfg)
		var wg sync.WaitGroup
		for range 8 {
			wg.Go(func() {
				got := p.nearest(q, &knnScratch{})
				if !slices.Equal(got, want) {
					t.Errorf("k=%d got %v want %v", k, got, want)
				}
			})
		}
		wg.Wait()
	}
}

func TestKNNRegionFallbacks(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	x := regionRows(1024, 64, 2)
	cfg := knnConfig{k: 7, metric: KNNEuclidean}
	p := newPackedKNNSearch(x, cfg)
	if p == nil || len(p.regions) != 2 {
		t.Fatal("expected two regions")
	}
	q := slices.Clone(x[1])
	q[5] = math.NaN()
	got, want := p.nearest(q, &knnScratch{}), newBallTree(x, ballL2, true).kNN(q, cfg.k)
	if !slices.EqualFunc(got, want, func(a, b neighbour) bool {
		return a.idx == b.idx && math.Float64bits(a.dist) == math.Float64bits(b.dist)
	}) {
		t.Fatal("NaN fallback mismatch")
	}
	x[1023][3] = math.Inf(1)
	if newPackedKNNSearch(x, cfg) != nil {
		t.Fatal("accepted infinite training coordinate")
	}
	if p := newPackedIndex(regionRows(1024, 64, 2)); p != nil && p.regions != nil {
		t.Fatal("changed DBSCAN index")
	}
}
