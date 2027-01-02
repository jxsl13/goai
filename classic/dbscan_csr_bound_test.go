package classic

import (
	"math"
	"slices"
	"testing"
)

func checkCSRRadiusPairs(t *testing.T, x [][]float64, p *csrRadius) {
	t.Helper()
	var s csrCandidates
	seen := make([]int, len(x))
	for i := range x {
		for _, j := range p.candidates(i, &s) {
			if seen[j] == i+1 {
				t.Fatalf("row %d duplicate %d", i, j)
			}
			seen[j] = i + 1
		}
		for j := range x {
			want := csrDistance(p.x.row(i), p.x.row(j), p.l1, math.Inf(1)) <= p.limit
			if want && seen[j] != i+1 || p.near(i, j) != want {
				t.Fatalf("radius %g L1 %t pair %d,%d", p.limit, p.l1, i, j)
			}
		}
	}
}

func TestCSRRadiusBounds(t *testing.T) {
	for _, l1 := range []bool{false, true} {
		x := (densityWorkload{name: "scattered", n: 513, d: 256}).sparseData()
		// Force a tie, an exact duplicate and two disjoint small rows.
		for _, row := range x[:6] {
			clear(row)
		}
		x[0][0], x[1][1] = .25, .25
		x[2][2], x[3][2] = .5, .5
		x[4][3], x[5][3] = 1e155, 1e155
		x[4][4] = .5
		metric := DBSCANEuclidean
		if l1 {
			metric = DBSCANManhattan
		}
		for _, eps := range []float64{math.Nextafter(.5, 0), .5, math.Nextafter(.5, 1)} {
			a := olsCSR(x)
			p := newCSRRadius(a, eps, l1)
			if p.posted == nil {
				t.Fatalf("expected bound index, L1=%t", l1)
			}
			checkCSRRadiusPairs(t, x, p)
			checkDensityGraph(t, x, eps, metric, 7)
			m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric), WithDBSCANMinSamples(7))
			got, err := m.FitCSR(a)
			if err != nil {
				t.Fatal(err)
			}
			core := m.CoreSampleIndices()
			want, err := m.Fit(x)
			if err != nil || !slices.Equal(got, want) || !slices.Equal(core, m.CoreSampleIndices()) {
				t.Fatal("CSR graph mismatch", err)
			}
		}
	}
}

func TestCSRRadiusCommonFeature(t *testing.T) {
	x := (densityWorkload{name: "local", n: 269, d: 128}).sparseData()
	for i, row := range x {
		row[127] = 1
		if i%29 == 1 {
			row[127] = 0
		}
		if i%31 == 2 {
			row[127] = .25
		}
	}
	for _, l1 := range []bool{false, true} {
		p := newCSRRadius(olsCSR(x), .5, l1)
		if p.ranges[0].anchor == 0 || p.ranges[1].anchor != 0 || p.ranges[2].anchor != 0 {
			t.Fatal("common value guard")
		}
		checkCSRRadiusPairs(t, x, p)
	}
}
