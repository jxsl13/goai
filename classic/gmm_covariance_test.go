package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestGMMPackedMoments(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 5))
	for _, d := range []int{1, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15, 16, 19, 32, 63, 64, 65, 129} {
		const n = 137
		x, _ := spatialData(n, d)
		resp := gmmRows(n, 3)
		for i := range resp {
			if i%7 != 0 {
				resp[i][1] = rng.Float64()
			}
		}
		for tail := range 5 {
			rows, weights := x[:n-tail], resp[:n-tail]
			mean, ref := make([]float64, d), make([]float64, d)
			sum := gmmMoment(mean, nil, rows, weights, 1)
			if sum != gmmMomentScalar(ref, nil, rows, weights, 1) || !slices.Equal(mean, ref) {
				t.Fatalf("d=%d mean mismatch", d)
			}
			for j := range mean {
				mean[j] /= sum
			}
			got := make([]float64, d)
			clear(ref)
			gmmMoment(got, mean, rows, weights, 1)
			gmmMomentScalar(ref, mean, rows, weights, 1)
			if !slices.Equal(got, ref) {
				t.Fatalf("d=%d variance mismatch", d)
			}
			if d < 12 {
				continue
			}
			model := GaussianMixture{nFeat: d, Means: [][]float64{nil, mean}, cov: gmmRows(2, d*d), chol: [][][]float64{nil, gmmRows(d, d)}}
			stride := (d + 3) &^ 3
			model.packedCovariance(rows, weights, 1, make([]float64, 4*stride), stride)
			for a := range d {
				for b := 0; b <= a; b++ {
					var want float64
					for i, row := range rows {
						want += (weights[i][1] * (row[a] - mean[a])) * (row[b] - mean[b])
					}
					if model.cov[1][a*d+b] != want {
						t.Fatalf("d=%d tail=%d covariance(%d,%d) mismatch", d, tail, a, b)
					}
				}
			}
		}
	}
}

func TestGMMExactFixedPoint(t *testing.T) {
	if sameHardAssignments([][]float64{{1, math.SmallestNonzeroFloat64}}, []int{0}) {
		t.Fatal("tiny responsibility discarded")
	}
	if sameHardAssignments([][]float64{{0, 1}}, []int{0}) {
		t.Fatal("changed label accepted")
	}
	for _, k := range []int{1, 3} {
		tc := mixtureCase{"separated", 256, 17, k, 19, GMMFull, 50}
		x, _ := tc.data()
		for _, limit := range []int{0, 1, 2, 7} {
			for _, tol := range []float64{0, 1e-3} {
				m := NewGaussianMixture(WithGMMComponents(k), WithGMMCovariance(GMMFull), WithGMMMaxIter(limit), WithGMMTol(tol), WithGMMSeed(1))
				if err := m.Fit(x); err != nil {
					t.Fatal(err)
				}
				want := limit
				if tol > 0 {
					want = min(2, limit)
				}
				if m.nIter != want || len(m.llHistory) != want || m.converged != (tol > 0 && limit >= 2) {
					t.Fatalf("k=%d maxIter=%d tol=%g iterations=%d converged=%v", k, limit, tol, m.nIter, m.converged)
				}
				for _, v := range m.llHistory {
					if v != m.llHistory[0] {
						t.Fatal("fixed point changed")
					}
				}
				if k == 1 {
					if _, err := m.Predict([][]float64{{1}}); err == nil {
						t.Fatal("accepted wrong feature count")
					}
				}
			}
		}
	}
}
