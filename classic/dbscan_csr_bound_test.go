package classic

import (
	"cmp"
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

// Rows outside the two tip clusters require the multi-column filter.
// The origin touches both tips but must stay a border point owned by
// the earlier cluster even when the small-row list is reordered.
func TestCSRRadiusSignPartition(t *testing.T) {
	const n, d = 385, 128
	x := gmmRows(n, d)
	for i := 9; i < n; i++ {
		r := x[i]
		r[5+i%23], r[64+i%47] = .75, -.75
		if i%2 == 0 {
			r[5+i%23], r[64+i%47] = -.75, .75
		}
	}
	for _, sign := range []float64{1, -1} {
		for i := 1; i < 9; i++ {
			x[i][0] = sign
			if i > 2 {
				x[i][0] *= 2
			}
			if i%2 == 0 {
				x[i][0] *= -1
			}
		}
		for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
			a := olsCSR(x)
			p := newCSRRadius(a, 1, metric == DBSCANManhattan)
			if p.posted == nil || len(p.small) != 3 || p.small[0] != 0 {
				t.Fatal("missing sorted radius index")
			}
			for col := range d {
				for _, v := range []float64{1, -1} {
					lo, hi := p.signRange(col, v)
					for k := lo; k < hi; k++ {
						value := p.posted[k]
						if (value < 0) != (v < 0) || value != x[p.ids[k]][col] {
							t.Fatalf("misaligned posting at %d", k)
						}
					}
				}
			}
			checkCSRRadiusPairs(t, x, p)
			m := NewDBSCAN(WithDBSCANEps(1), WithDBSCANMetric(metric), WithDBSCANMinSamples(4))
			got, err := m.FitCSR(a)
			if err != nil || m.core[0] || !slices.Equal(got[:9], []int{0, 0, 1, 0, 1, 0, 1, 0, 1}) {
				t.Fatalf("sign=%g metric=%d labels=%v err=%v", sign, metric, got, err)
			}
		}
	}
}

func TestCSRRadiusOppositeSigns(t *testing.T) {
	x := (densityWorkload{name: "scattered", n: 513, d: 256}).sparseData()
	for _, r := range x[:12] {
		clear(r)
	}
	for i, v := range []float64{.25, -.25, .125, -.125, .375, -.375, 1, -1} {
		x[i][0] = v
	}
	x[8][1], x[9][2] = .25, -.25
	// Same-sign overlap in one column and opposite signs in another.
	x[10][0], x[11][0] = .5, .5
	x[10][1], x[11][1] = .25, -.25
	for _, l1 := range []bool{false, true} {
		for _, eps := range []float64{math.Nextafter(.5, 0), .5, math.Nextafter(.5, 1)} {
			a := olsCSR(x)
			p := newCSRRadius(a, eps, l1)
			if p.posted == nil {
				t.Fatal("missing bound index")
			}
			if !slices.IsSortedFunc(p.small, func(i, j int) int { return cmp.Compare(p.norms[i], p.norms[j]) }) {
				t.Fatal("small rows not sorted")
			}
			checkCSRRadiusPairs(t, x, p)
		}
	}
}
