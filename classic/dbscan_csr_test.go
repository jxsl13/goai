package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestDBSCANCSRGraph(t *testing.T) {
	rng := rand.New(rand.NewPCG(917, 26))
	for _, d := range []int{9, 128, 513} {
		x := gmmRows(263, d)
		for i, row := range x {
			if i%13 == 0 {
				continue
			}
			row[i%7] = 1.25
			for range 4 {
				row[rng.IntN(d)] = float64(rng.IntN(7)-3) * .125
			}
		}
		input := olsCSR(x)
		for _, metric := range []DBSCANMetric{DBSCANManhattan, DBSCANEuclidean} {
			for _, eps := range []float64{math.Nextafter(.5, 0), .5, math.Nextafter(.5, 1), 1.25} {
				checkDensityGraph(t, x, eps, metric, 5)
				m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric))
				want, err := m.Fit(x)
				if err != nil {
					t.Fatal(err)
				}
				core := m.CoreSampleIndices()
				got, err := m.FitCSR(input)
				if err != nil || !slices.Equal(got, want) || !slices.Equal(core, m.CoreSampleIndices()) {
					t.Fatalf("d=%d metric=%v eps=%v err=%v", d, metric, eps, err)
				}
			}
		}
	}
}

func TestCSRRadiusCandidates(t *testing.T) {
	for _, scale := range []float64{math.SmallestNonzeroFloat64, 0x1p-535, 1, 1e145, 1e155} {
		x := gmmRows(59, 513)
		for i, r := range x {
			if i%5 != 0 {
				r[0] = 4 * scale
			}
			r[1+128*(i%4)] = scale * float64(i%3)
			r[2+i] = scale * float64(i%7) / 8
		}
		for _, metric := range []DBSCANMetric{DBSCANManhattan, DBSCANEuclidean} {
			for _, eps := range []float64{scale, scale * 1.5, scale * 4} {
				m := NewDBSCAN(WithDBSCANMetric(metric), WithDBSCANEps(eps))
				p := newCSRRadius(olsCSR(x), eps, metric == DBSCANManhattan)
				var scratch csrCandidates
				for i, r := range x {
					ids := p.candidates(i, &scratch)
					seen := make([]bool, len(x))
					for _, j := range ids {
						if seen[j] {
							t.Fatalf("duplicate candidate %d", j)
						}
						seen[j] = true
					}
					for j, q := range x {
						want := m.dist(r, q, eps*eps)
						if (want && !seen[j]) || p.near(i, j) != want {
							t.Fatalf("scale=%g eps=%g metric=%v i=%d j=%d", scale, eps, metric, i, j)
						}
					}
				}
			}
		}
	}
}

func TestDBSCANCSRBorder(t *testing.T) {
	x := CSR{Cols: 1 << 30, RowPtr: []int{0, 0, 1, 2, 3, 4, 5, 6, 7, 8}, ColInd: []int{7, 7, 7, 7, 7, 7, 7, 7}, Values: []float64{1, -1, 2, -2, 2, -2, 2, -2}}
	m := NewDBSCAN(WithDBSCANEps(1), WithDBSCANMinSamples(4))
	want := []int{0, 0, 1, 0, 1, 0, 1, 0, 1}
	for range 2 {
		got, err := m.FitCSR(x)
		if err != nil || !slices.Equal(got, want) || m.core[0] {
			t.Fatalf("border %v %v", got, err)
		}
		for i := range x.Values {
			x.Values[i] = -x.Values[i]
		}
	}
	x.ColInd[0] = x.Cols
	if _, err := m.FitCSR(x); err == nil || !slices.Equal(m.Labels(), want) {
		t.Fatal("invalid CSR changed fitted model")
	}
	empty := CSR{Cols: 99, RowPtr: []int{0, 0, 0, 0, 0}}
	if got, err := m.FitCSR(empty); err != nil || !slices.Equal(got, []int{0, 0, 0, 0}) {
		t.Fatal(got, err)
	}
}
