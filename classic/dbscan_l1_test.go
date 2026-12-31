package classic

import (
	"math"
	"slices"
	"testing"
)

func TestManhattanRadiusBoundary(t *testing.T) {
	for _, d := range []int{6, 7, 8, 9, 16, 31, 255, 256} {
		x, _ := spatialData(517, d)
		x[516] = x[0]
		masks := make([]uint64, (len(x)+knnTile-1)/knnTile)
		for _, i := range []int{0, 7, 31, 515} {
			r := knnDist(x[i], x[i+1], KNNManhattan)
			for _, eps := range []float64{math.SmallestNonzeroFloat64, math.Nextafter(r, 0), r, math.Nextafter(r, math.Inf(1))} {
				search := newManhattanRadius(x, eps)
				if search == nil {
					t.Fatalf("missing filter for d=%d eps=%g", d, eps)
				}
				for _, q := range []int{i, i + 1, 516} {
					var want []int
					for j, row := range x {
						if knnDist(x[q], row, KNNManhattan) <= eps {
							want = append(want, j)
						}
					}
					got := search(q, masks, nil)
					slices.Sort(got)
					if !slices.Equal(got, want) {
						t.Fatalf("d=%d eps=%g query=%d got %d want %d", d, eps, q, len(got), len(want))
					}
				}
			}
		}
	}
}

func TestManhattanRadiusFallback(t *testing.T) {
	for _, d := range []int{5, 257} {
		x, _ := spatialData(300, d)
		if newManhattanRadius(x, 1) != nil {
			t.Fatalf("unexpected filter for d=%d", d)
		}
	}
	x, _ := spatialData(300, 8)
	if newManhattanRadius(x, math.MaxFloat64) != nil {
		t.Fatal("expected overflow fallback")
	}
	for _, row := range x {
		row[0] += 1e30
	}
	if newManhattanRadius(x, 1) != nil {
		t.Fatal("expected large offset fallback")
	}
}

// Exercise lane carries, feature padding and nonzero tile offsets without
// the float64 verification step hiding false positives in the filter.
func TestManhattanTiles(t *testing.T) {
	const n = 48
	for _, d := range []int{6, 8, 15, 33, 255, 256} {
		order := make([]int, n)
		codes := make([]byte, n*d)
		for i := range order {
			order[i] = (i*17 + 1) % n
			for j := range d {
				v := (i*41 + j*67) % (knnZero * 2)
				if i == 0 {
					v = 0
				}
				if i == 1 {
					v = 2*knnZero - 1
				}
				codes[i*d+j] = byte(v)
			}
		}
		for _, query := range []int{0, 1, 7} {
			var sums [n]uint64
			for k, i := range order {
				for j := range d {
					delta := int(codes[i*d+j]) - int(codes[query*d+j])
					sums[k] += uint64(max(delta, -delta))
				}
			}
			for _, limit := range sums {
				score := manhattanTiles(codes, order, d, limit)
				var masks [2]uint64
				score(query, 1, masks[:])
				for k, sum := range sums[knnTile:] {
					hit := masks[k/knnTile]>>(4*(k%knnTile))&1 != 0
					if hit != (sum <= limit) {
						t.Fatalf("d=%d query=%d k=%d sum=%d limit=%d", d, query, k, sum, limit)
					}
				}
			}
		}
	}
}
