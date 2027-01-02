package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestKNNShortCosts(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 715))
	row := func(n int, scale float64) csrRow {
		cols := make([]int, n)
		vals := make([]float64, n)
		for j := range cols {
			if j > 0 {
				cols[j] = cols[j-1] + 1 + rng.IntN(3)
			}
			vals[j] = scale * (rng.Float64() - .5)
		}
		return csrRow{cols, vals}
	}
	for _, scale := range []float64{math.SmallestNonzeroFloat64, 0x1p-525, 1e-120, 1, 1e145, 1e154, math.MaxFloat64} {
		for n := 1; n <= 8; n++ {
			for m := 1; m <= 8; m++ {
				for rep := range 32 {
					a, b := row(n, scale), row(m, scale)
					if rep%4 == 0 {
						a.vals[0] = math.Copysign(0, -1)
						b.vals[0] = 0
					}
					if rep%3 == 0 {
						for _, r := range []csrRow{a, b} {
							for j := range r.cols {
								r.cols[j] += math.MaxInt - 32
							}
						}
					}
					for _, l1 := range []bool{false, true} {
						want := csrDistance(a, b, l1, math.Inf(1))
						got := knnShortCost(a, b, l1)
						if math.Float64bits(got) != math.Float64bits(want) {
							t.Fatalf("n=%d m=%d l1=%t scale=%g got %g want %g", n, m, l1, scale, got, want)
						}
					}
				}
			}
		}
	}
}

func TestKNNLeadingColumnBound(t *testing.T) {
	for _, tc := range []struct {
		name string
		x    [][]float64
		q    []float64
	}{
		{"equal cutoff", [][]float64{{1, 0, .25}, {0, 3, .25}}, []float64{0, 1, .25}},
		{"empty row", [][]float64{{0, 0}, {0, 2.5}}, []float64{0, 1}},
		{"next column shared", [][]float64{{0, 1}, {2.5, 1}}, []float64{1, 1}},
		{"later pivot", [][]float64{{.25, 0}, {.25, 2.2}}, []float64{.25, 1}},
		{"intervening terms", [][]float64{{1, .25, 0, -.25}, {0, 0, 3.5, -.25}}, []float64{0, 0, 1, -.25}},
		{"different signs", [][]float64{{-1, 0, .25}, {0, 2.8, .25}}, []float64{0, 1, .25}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			train := olsCSR(tc.x)
			query := olsCSR([][]float64{tc.q})
			for k := 1; k <= len(tc.x); k++ {
				cfg := knnConfig{k: k, metric: KNNManhattan}
				index := newCSRNeighbors(train, cfg).sparse
				got := index.nearest(query.row(0), new(knnScratch))
				if want := nearest(tc.x, tc.q, cfg); !slices.Equal(got, want) {
					t.Fatalf("k=%d got %v want %v", k, got, want)
				}
			}
		})
	}
}
