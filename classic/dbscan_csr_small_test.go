package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Include multiple shared prefix columns, mandatory columns after
// the first entry, empty rows and a full-scan fallback.
func TestCSRRequiredPostings(t *testing.T) {
	rng := rand.New(rand.NewPCG(473, 51))
	x := gmmRows(193, 64)
	for i, r := range x {
		switch {
		case i == 0:
		case i < 65:
			r[0], r[1] = .25, .25
			r[2+i%13] = rng.Float64() * .125
		case i < 150:
			r[0], r[1], r[63] = .75, .75, .0625
		default:
			r[0], r[3+i%31] = .125, 1.125
		}
	}
	for _, l1 := range []bool{false, true} {
		for _, eps := range []float64{math.Nextafter(1, 0), 1, math.Nextafter(1, 2)} {
			a := olsCSR(x)
			p := newCSRRadius(a, eps, l1)
			if p.requiredEnd == nil {
				t.Fatal("missing required index")
			}
			for col, end := range p.requiredEnd {
				for k := p.offsets[col]; k < p.offsets[col+1]; k++ {
					r := p.ranges[p.ids[k]]
					required := !r.small && slices.Contains(a.ColInd[r.lo:r.hi], col)
					if required != (k < end) {
						t.Fatalf("column=%d posting=%d required=%v", col, k, required)
					}
				}
			}
			checkCSRRadiusPairs(t, x, p)
			// This query shares two prefix entries with most outside rows.
			if len(p.candidates(1, new(csrCandidates))) != len(x) {
				t.Fatal("expected scan fallback")
			}
		}
	}
}

func TestDBSCANCSROriginBorder(t *testing.T) {
	x := gmmRows(161, 16)
	x[0][0] = .5
	x[1][0], x[2][0] = -.5, 1.5
	for i := 3; i < 70; i++ {
		x[i][0] = -.75
	}
	for i := 70; i < 80; i++ {
		x[i][0] = 2.25
	}
	for i := 80; i < len(x); i++ {
		x[i][1+i%15] = 4
	}
	for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
		for first := range 2 {
			input := olsCSR(x)
			p := newCSRRadius(input, 1, metric == DBSCANManhattan)
			if p.requiredEnd == nil {
				t.Fatal("missing required index")
			}
			m := NewDBSCAN(WithDBSCANEps(1), WithDBSCANMetric(metric), WithDBSCANMinSamples(4))
			got, err := m.FitCSR(input)
			if err != nil || m.core[0] || got[0] != 0 || got[1] != 0 || got[2] != 1 {
				t.Fatalf("metric=%v first=%d labels=%v err=%v", metric, first, got, err)
			}
			checkDensityGraph(t, x, 1, metric, 4)
			x[1], x[2] = x[2], x[1]
		}
	}
}

func TestCSRRequiredMixedRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(91, 63))
	for _, d := range []int{24, 131} {
		x := gmmRows(197, d)
		for i, r := range x {
			if i%7 == 0 {
				continue
			}
			for range 4 {
				r[rng.IntN(d)] = float64(rng.IntN(7)-3) * .0625
			}
			if i%2 != 0 {
				r[rng.IntN(d)] = 1
			}
		}
		for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
			for _, eps := range []float64{.5, .75} {
				input := olsCSR(x)
				p := newCSRRadius(input, eps, metric == DBSCANManhattan)
				if p.requiredEnd == nil {
					t.Fatal("missing required index")
				}
				checkCSRRadiusPairs(t, x, p)
				for _, minimum := range []int{1, 7, 33, 96} {
					m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric), WithDBSCANMinSamples(minimum))
					got, err := m.FitCSR(input)
					if err != nil {
						t.Fatal(err)
					}
					core := m.CoreSampleIndices()
					want, err := m.Fit(x)
					if err != nil || !slices.Equal(got, want) || !slices.Equal(core, m.CoreSampleIndices()) {
						t.Fatalf("d=%d metric=%v eps=%g minimum=%d err=%v", d, metric, eps, minimum, err)
					}
				}
			}
		}
	}
}
