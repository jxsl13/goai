package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Use the complete radius graph as the oracle for both public APIs.
func checkSetDensity(t *testing.T, x [][]float64, eps float64, metric DBSCANMetric, minSamples int) {
	t.Helper()
	checkDensityGraph(t, x, eps, metric, minSamples)
	m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric), WithDBSCANMinSamples(minSamples))
	want, err := m.Fit(x)
	if err != nil {
		t.Fatal(err)
	}
	core := m.CoreSampleIndices()
	a := olsCSR(x)
	check := func() {
		got, err := m.FitCSR(a)
		if err != nil || !slices.Equal(got, want) || !slices.Equal(m.CoreSampleIndices(), core) {
			t.Fatalf("metric=%d eps=%g min=%d err=%v", metric, eps, minSamples, err)
		}
	}
	check()
	// Force collisions if a folded posting index were used directly.
	a.Cols = 1 << 29
	for j := range a.ColInd {
		a.ColInd[j] *= 1 << 16
	}
	original := slices.Clone(a.ColInd)
	check()
	if !slices.Equal(a.ColInd, original) {
		t.Fatal("modified sparse input")
	}
}

func TestDBSCANSetBoundaries(t *testing.T) {
	rng := rand.New(rand.NewPCG(918, 11))
	x := gmmRows(263, 128)
	for i, row := range x {
		if i%11 == 0 {
			continue
		}
		for range i % 9 {
			row[rng.IntN(96)] = 1
		}
	}
	for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
		for _, limit := range []float64{1, 2, 4, 8} {
			radius := limit
			if metric == DBSCANEuclidean {
				radius = math.Sqrt(limit)
			}
			for _, eps := range []float64{math.Nextafter(radius, 0), radius, math.Nextafter(radius, math.Inf(1))} {
				checkSetDensity(t, x, eps, metric, 17)
			}
		}
	}
}

func TestDBSCANSetSharedBorder(t *testing.T) {
	x := gmmRows(131, 48)
	for i, row := range x {
		row[47] = 1
		if i > 0 {
			row[i%2] = 1
		}
		if i > 2 {
			row[i%2+2] = 1
		}
	}
	// The first row is reachable from either tip. The earlier core
	// component owns it, including when a universal column is removed.
	for _, k := range []int{1, 4, 65, 132} {
		checkSetDensity(t, x, 1, DBSCANManhattan, k)
	}
}

func TestDBSCANSetSizes(t *testing.T) {
	for _, width := range []int{0, 1, 3, 32, 33} {
		x := gmmRows(129, 72)
		for i, row := range x {
			if i%19 == 0 {
				continue
			}
			for j := range width {
				row[j+i%9] = 1
			}
		}
		checkSetDensity(t, x, .5, DBSCANEuclidean, 8)
		checkSetDensity(t, x, 2.1, DBSCANManhattan, 7)
		checkSetDensity(t, x, math.Inf(1), DBSCANEuclidean, 129)
	}
}

func TestDBSCANSetExplicitZero(t *testing.T) {
	x := gmmRows(163, 16)
	for i, row := range x {
		row[i%16] = 1
	}
	a := olsCSR(x)
	a.Values[7] = 0
	clear(x[7])
	m := NewDBSCAN(WithDBSCANEps(.5))
	want, _ := m.Fit(x)
	got, err := m.FitCSR(a)
	if err != nil || !slices.Equal(got, want) {
		t.Fatal("explicit zero changed labels", err)
	}
}
