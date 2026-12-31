package classic

import (
	"math"
	"slices"
	"testing"
)

func TestKNNFittedRanges(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	for _, tc := range knnWorkloads {
		switch tc.name {
		case "clusters", "offsets", "separated", "outlier", "image", "tail":
		default:
			continue
		}
		x, _, q := tc.data()
		cfg := knnConfig{k: tc.k, metric: KNNEuclidean}
		index := newKNNSearch(x, cfg)
		// The narrower portable encoding may select the ball tree
		// for the nearly coincident rows in separated clusters.
		if index.packed == nil && tc.name != "separated" {
			t.Fatalf("expected packed search for %s", tc.name)
		}
		var scratch knnScratch
		for _, row := range append(q[:4:4], x[len(x)-1]) {
			got, want := index.search(row, &scratch), nearest(x, row, cfg)
			if !slices.Equal(got, want) {
				t.Fatalf("%s got %v want %v", tc.name, got, want)
			}
		}
	}
}

func TestKNNSingleBinRadius(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	x, _ := knnGeometryData(1031, 64, "uniform")
	p := newPackedIndex(x)
	if p == nil {
		t.Fatal("no packed index")
	}
	if p.projScale != 0 {
		p.singleBin()
		p.maxError = math.Sqrt(p.packRows(0, len(x)))
	}
	masks := make([]uint64, (len(x)+knnTile-1)/knnTile)
	for _, eps := range []float64{0, .5, 2.9, 3.2, 10} {
		for _, i := range []int{0, 1, 512, 1030} {
			got, _ := p.radiusCandidates(x[i], eps, eps*eps, masks, nil, 0)
			var want []int
			for j, row := range x {
				if squaredEuclidean(row, x[i]) <= eps*eps {
					want = append(want, j)
				}
			}
			slices.Sort(got)
			if !slices.Equal(got, want) {
				t.Fatalf("eps=%g query=%d radius mismatch", eps, i)
			}
		}
	}
}

func TestKNNKeepSeparatedProjections(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	for _, tc := range knnWorkloads {
		if tc.name != "clusters" {
			continue
		}
		x, _, _ := tc.data()
		p := buildPackedIndex(x, 1)
		if p == nil || p.projScale == 0 {
			t.Fatal("lost the separation between clusters")
		}
	}
}

func TestKNNWideRadiusParity(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed search")
	}
	for _, d := range []int{32, 63, 64, 127, 128} {
		x, _ := knnGeometryData(1031, d, "uniform")
		p := newPackedIndex(x)
		if p == nil {
			t.Fatalf("missing index d=%d", d)
		}
		masks := make([]uint64, (len(x)+knnTile-1)/knnTile)
		for i := range 5 {
			r := math.Sqrt(squaredEuclidean(x[i], x[i+1]))
			for _, eps := range []float64{math.Nextafter(r, 0), r, math.Nextafter(r, math.Inf(1))} {
				got, _ := p.radiusCandidates(x[i], eps, eps*eps, masks, nil, 0)
				var want []int
				for j, row := range x {
					if squaredEuclidean(row, x[i]) <= eps*eps {
						want = append(want, j)
					}
				}
				slices.Sort(got)
				if !slices.Equal(got, want) {
					t.Fatalf("d=%d eps=%g query=%d radius mismatch", d, eps, i)
				}
			}
		}
	}
}
