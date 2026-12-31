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

// Compare both covariance paths and the factorization to ordered scalar
// updates. Include short final batches and both sides of the sparsity cutoff.
func TestGMMCovariancePanels(t *testing.T) {
	rng := rand.New(rand.NewPCG(913, 75))
	for _, d := range []int{8, 15, 16, 17, 24, 32, 63, 64, 72} {
		x := make([][]float64, 67)
		resp := gmmRows(len(x), 2)
		for i := range x {
			x[i] = make([]float64, d+2)[1 : d+1]
			for j := range x[i] {
				x[i][j] = rng.NormFloat64()
			}
		}
		m := NewGaussianMixture(WithGMMComponents(2), WithGMMCovariance(GMMFull), WithGMMRegCovar(.2), WithGMMMaxIter(0))
		if err := m.Fit(x); err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{31, 32, 33, 63, 64, 67} {
			for _, zeros := range []int{0, 15, 16, 23} {
				var total float64
				for i, r := range resp[:n] {
					r[1] = rng.Float64()
					if i < zeros || i >= 32 && i%5 == 0 {
						r[1] = 0
					}
					total += r[1]
				}
				inv := 1 / total
				clear(m.cov[1])
				if err := m.updateFull(x[:n], resp[:n], 1, inv, make([]float64, 4*((d+3)&^3))); err != nil {
					t.Fatal(err)
				}
				mean := m.Means[1]
				want := gmmRows(d, d)
				var half float64
				for i := range d {
					for j := 0; j <= i; j++ {
						var sum float64
						for r, row := range x[:n] {
							sum += (resp[r][1] * (row[i] - mean[i])) * (row[j] - mean[j])
						}
						sum = float64(sum * inv)
						if i == j {
							sum += m.cfg.regCovar
						}
						if sum != m.cov[1][i*d+j] || sum != m.cov[1][j*d+i] {
							t.Fatalf("d=%d n=%d zeros=%d covariance %d,%d", d, n, zeros, i, j)
						}
						for k := range j {
							sum -= want[i][k] * want[j][k]
						}
						if i == j {
							want[i][j] = math.Sqrt(sum)
							half += math.Log(want[i][j])
						} else {
							want[i][j] = sum / want[j][j]
						}
						if want[i][j] != m.chol[1][i][j] {
							t.Fatalf("d=%d n=%d zeros=%d factor %d,%d", d, n, zeros, i, j)
						}
					}
				}
				if half != m.logDetHalf[1] {
					t.Fatalf("d=%d n=%d log determinant", d, n)
				}
			}
		}
	}
}

// Exercise the final partial Gram panel after compaction of zero weights.
// Each input row is separately allocated and starts one element into its
// backing store. Padding in the workspace must not affect real entries.
func TestGMMPackedPanelEdges(t *testing.T) {
	rng := rand.New(rand.NewPCG(3137, 91))
	for _, d := range []int{12, 13, 14, 15, 16, 23, 24, 31, 32, 33, 65, 511, 513} {
		stride := (d + 3) &^ 3
		x := make([][]float64, 135)
		resp := gmmRows(len(x), 2)
		mean := make([]float64, d)
		for j := range mean {
			mean[j] = rng.NormFloat64()
		}
		for i := range x {
			row := make([]float64, d+2)
			row[0], row[d+1] = math.NaN(), math.NaN()
			x[i] = row[1 : d+1 : d+1]
			for j := range x[i] {
				x[i][j] = rng.NormFloat64()
			}
			if i%19 != 0 {
				resp[i][1] = rng.Float64()
			}
		}
		backing := make([]float64, d*d+2)
		backing[0], backing[len(backing)-1] = 41, 52
		cov := backing[1 : len(backing)-1 : len(backing)-1]
		m := GaussianMixture{nFeat: d, Means: [][]float64{nil, mean}, cov: [][]float64{nil, cov}, chol: [][][]float64{nil, gmmRows(d, d)}}
		buf := make([]float64, 4*stride)
		for i := range buf {
			buf[i] = math.NaN()
		}
		for _, n := range []int{15, 16, 67, 68, 69, 135} {
			clear(cov)
			m.packedCovariance(x[:n], resp[:n], 1, buf, stride)
			if backing[0] != 41 || backing[len(backing)-1] != 52 {
				t.Fatal("covariance wrote outside its slab")
			}
			for a := range d {
				if d > 128 && a%31 != 0 && a != d-1 {
					continue
				}
				for b := 0; b <= a; b++ {
					var want float64
					for i, row := range x[:n] {
						want += (resp[i][1] * (row[a] - mean[a])) * (row[b] - mean[b])
					}
					if got := cov[a*d+b]; got != want {
						t.Fatalf("d=%d n=%d entry %d,%d got %g want %g", d, n, a, b, got, want)
					}
				}
			}
		}
	}
}
