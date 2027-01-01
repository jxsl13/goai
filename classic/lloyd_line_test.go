package classic

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestLloydLineExhaustive(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 80))
	for _, k := range []int{2, 3, 7, 32, 97, 128} {
		for _, kind := range []string{"random", "ties", "offset", "tiny", "huge", "ascending", "descending"} {
			x := gmmRows(271, 1)
			for _, row := range x {
				v := rng.NormFloat64()
				switch kind {
				case "ties":
					v = math.Round(v * 4)
				case "offset":
					v += 1e10
				case "tiny":
					v *= 1e-161
				case "huge":
					v *= 1e140
				}
				row[0] = v
			}
			init := copyMatrix(x[:k])
			if k >= 3 {
				init[1][0] = init[2][0]
			}
			if kind == "ascending" || kind == "descending" {
				slices.SortFunc(x, func(a, b []float64) int { return cmp.Compare(a[0], b[0]) })
				if kind == "descending" {
					slices.Reverse(x)
				}
			}
			for _, steps := range []int{1, 3, 9, 23} {
				want, labels := exhaustiveLloyd(x, init, steps)
				got, actual, err := KMeans(x, init, steps)
				if err != nil || !slices.Equal(labels, actual) {
					t.Fatalf("k=%d %s steps=%d labels differ: %v", k, kind, steps, err)
				}
				for c := range got {
					if math.Float64bits(got[c][0]) != math.Float64bits(want[c][0]) {
						t.Fatalf("k=%d %s steps=%d center %d got %g want %g", k, kind, steps, c, got[c][0], want[c][0])
					}
				}
			}
		}
	}
}

func TestLloydLineChangingIntervals(t *testing.T) {
	// Exercise moving and coincident centers, overlapping uncertainty
	// intervals and an ambiguous observation reentering a certified range.
	values := []float64{-8, -4, -1, math.Nextafter(0, -1), 0, math.Nextafter(0, 1), 1, 2, 3, 4, 8}
	order := make([]int, len(values))
	x := gmmRows(len(values), 1)
	for i, v := range values {
		order[i] = i
		x[i][0] = v
	}
	labels := make([]int, len(values))
	points := make([]lineCenter, 5)
	for i := range points {
		points[i].id = i
	}
	for _, positions := range [][5]float64{{3, -1, 1, -3, 8}, {1, 1, 1, 1, 1}, {5, 2, -1, -1, 0}, {1, math.Nextafter(1, 2), 1, -1, -8}, {-8, -2, 2, 4, 8}, {3, -1, 1, -3, 8}} {
		centers := gmmRows(5, 1)
		for i, v := range positions {
			centers[i][0] = v
		}
		_, want := exhaustiveLloyd(x, centers, 1)
		changed := !slices.Equal(labels, want)
		if lineAssign(values, order, points, centers, labels, 8) != changed || !slices.Equal(labels, want) {
			t.Fatalf("centers %v got %v want %v", positions, labels, want)
		}
	}
}
