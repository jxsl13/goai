package classic

import (
	"math"
	"slices"
	"testing"
)

// Use the scalar per-component density as an independent reference for
// vector blocks, scalar tails, normalization and direct label selection.
func TestGMMOutputsMatchScalar(t *testing.T) {
	for _, cov := range []GMMCovariance{GMMDiag, GMMFull} {
		for _, d := range []int{1, 3, 4, 5, 6, 7, 8, 17, 30, 31, 32, 33, 64} {
			for _, k := range []int{1, 3, 6, 8} {
				x, _ := spatialData(313, d)
				m := NewGaussianMixture(WithGMMComponents(k), WithGMMCovariance(cov), WithGMMMaxIter(3), WithGMMSeed(1))
				if err := m.Fit(x); err != nil {
					t.Fatal(err)
				}
				// Public weights may change after Fit.
				if k > 1 {
					m.Weights[0], m.Weights[1] = m.Weights[1], m.Weights[0]
				}
				p, err := m.PredictProba(x)
				if err != nil {
					t.Fatal(err)
				}
				scores, err := m.ScoreSamples(x)
				if err != nil {
					t.Fatal(err)
				}
				labels, err := m.Predict(x)
				if err != nil {
					t.Fatal(err)
				}
				lr, prob, y := make([]float64, k), make([]float64, k), make([]float64, d)
				for i, row := range x {
					for c := range k {
						density, err := m.logGaussian(row, c, y)
						if err != nil {
							t.Fatal(err)
						}
						lr[c] = math.Log(m.Weights[c]) + density
					}
					ll := gmmNormalize(prob, lr, true)
					best := slices.Index(prob, slices.Max(prob))
					if !slices.Equal(p[i], prob) || scores[i] != ll || labels[i] != best {
						t.Fatalf("cov=%v d=%d k=%d row=%d probabilities %v want %v, score %g want %g, label %d want %d", cov, d, k, i, p[i], prob, scores[i], ll, labels[i], best)
					}
				}
			}
		}
	}
}

func TestGMMRoundedLabel(t *testing.T) {
	for _, lr := range [][]float64{{0, 1e-20, -2}, {-1, 0, 0}, {-1, 0, 1e-12}, {math.Inf(-1), math.Inf(-1)}, {-1, math.Inf(1)}, {math.NaN(), 2, 1}, {0, 1, math.NaN()}} {
		p := make([]float64, len(lr))
		gmmNormalize(p, lr, false)
		best := 0
		for i, v := range p {
			if v > p[best] {
				best = i
			}
		}
		if got := gmmLabel(slices.Clone(lr)); got != best {
			t.Fatalf("log probabilities %v normalized %v got %d want %d", lr, p, got, best)
		}
	}
}

// Check the weighted covariance loop and all partial blocks against
// direct sample-order accumulation, including diagonal regularization.
func TestGMMFullCovarianceReference(t *testing.T) {
	for n := 1024; n <= 1027; n++ {
		const d = 9
		x, _ := spatialData(n, d)
		m := NewGaussianMixture(WithGMMComponents(1), WithGMMCovariance(GMMFull), WithGMMRegCovar(.2), WithGMMMaxIter(0))
		if err := m.Fit(x); err != nil {
			t.Fatal(err)
		}
		resp := gmmRows(n, 1)
		var sum float64
		for i := range resp {
			resp[i][0] = float64(1+i%9) / 9
			sum += resp[i][0]
		}
		if err := m.mStep(x, resp, gmmRows(1, 4*d), make([]error, 1)); err != nil {
			t.Fatal(err)
		}
		for i := range d {
			for j := 0; j <= i; j++ {
				var v float64
				for r, row := range x {
					v += (resp[r][0] * (row[i] - m.Means[0][i])) * (row[j] - m.Means[0][j])
				}
				v = float64(v * (1 / sum))
				if i == j {
					v += m.cfg.regCovar
				}
				if m.cov[0][i*d+j] != v || m.cov[0][j*d+i] != v {
					t.Fatalf("n%d covariance(%d,%d) %g want %g", n, i, j, m.cov[0][i*d+j], v)
				}
			}
		}
	}
}
