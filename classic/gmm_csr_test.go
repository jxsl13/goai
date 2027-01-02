package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

var sparseMixtures = []mixtureCase{
	{"overlap", 2048, 128, 3, 1024, GMMDiag, .35},
	{"tokens", 4096, 1024, 8, 2048, GMMDiag, 12},
	{"wide", 1024, 4096, 4, 512, GMMDiag, 12},
	{"shared", 2048, 256, 4, 512, GMMDiag, 12},
	{"scattered", 2048, 256, 4, 512, GMMDiag, 12},
	{"denseCSR", 1024, 128, 3, 512, GMMDiag, 12},
}

func (tc mixtureCase) sparseData() ([][]float64, [][]float64) {
	rng := rand.New(rand.NewPCG(45, 133))
	data := gmmRows(tc.n+tc.q, tc.d)
	for i, row := range data {
		switch tc.name {
		case "shared":
			for j := range 32 {
				row[tc.k+j] = rng.NormFloat64()
			}
		case "scattered":
			for j := range 32 {
				row[tc.k+7*j] = rng.NormFloat64()
			}
		case "denseCSR":
			for j := range row {
				row[j] = rng.NormFloat64()
			}
		}
		row[i%tc.k] = tc.gap + rng.NormFloat64()
		for range 7 {
			row[tc.k+rng.IntN(tc.d-tc.k)] = rng.NormFloat64()
		}
	}
	return data[:tc.n], data[tc.n:]
}

func checkMixtureValues(t *testing.T, a, b []float64) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatal("length mismatch")
	}
	for i, v := range a {
		if !(math.Abs(v-b[i]) <= 1e-9*(1+math.Abs(b[i]))) {
			t.Fatalf("entry %d got %g want %g", i, v, b[i])
		}
	}
}

func checkMixtureCSR(t *testing.T, m *GaussianMixture, q [][]float64) {
	t.Helper()
	x := olsCSR(q)
	n, k := len(q), m.cfg.k
	scores, prob, labels := make([]float64, n), make([]float64, n*k), make([]int, n)
	if err := m.EvaluateInto(scores, prob, labels, q); err != nil {
		t.Fatal(err)
	}
	for mask := range 8 {
		var a, b []float64
		var c []int
		if mask&1 != 0 {
			a = make([]float64, n)
		}
		if mask&2 != 0 {
			b = make([]float64, n*k)
		}
		if mask&4 != 0 {
			c = make([]int, n)
		}
		if err := m.EvaluateCSRInto(a, b, c, x); err != nil {
			t.Fatal(err)
		}
		if a != nil {
			checkMixtureValues(t, a, scores)
		}
		if b != nil {
			checkMixtureValues(t, b, prob)
		}
		if c != nil && !slices.Equal(c, labels) {
			t.Fatalf("label mismatch for mask %d", mask)
		}
	}
}

func TestGMMCSR(t *testing.T) {
	for _, tc := range sparseMixtures {
		t.Run(tc.name, func(t *testing.T) {
			x, q := tc.sparseData()
			m, ref := tc.model(), tc.model()
			if err := m.FitCSR(olsCSR(x)); err != nil {
				t.Fatal(err)
			}
			if err := ref.Fit(x); err != nil {
				t.Fatal(err)
			}
			checkMixtureValues(t, m.Weights, ref.Weights)
			checkMixtureValues(t, m.llHistory, ref.llHistory)
			for c := range m.Means {
				checkMixtureValues(t, m.Means[c], ref.Means[c])
				checkMixtureValues(t, m.cov[c], ref.cov[c])
			}
			checkMixtureCSR(t, m, q)
			checkMixtureCSR(t, ref, q[:17])
		})
	}
}

func TestGMMCSREdges(t *testing.T) {
	m := NewGaussianMixture()
	x := CSR{Cols: 3, RowPtr: []int{0, 0, 2, 3}, ColInd: []int{0, 2, 1}, Values: []float64{0, 3, -2}}
	if m.EvaluateCSRInto(nil, nil, nil, x) == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x); err != nil {
		t.Fatal(err)
	}
	checkMixtureValues(t, m.Means[0], []float64{0, -2.0 / 3, 1})
	checkMixtureValues(t, m.cov[0], []float64{1e-6, 8.0/9 + 1e-6, 2 + 1e-6})
	checkMixtureCSR(t, m, [][]float64{{0, 0, 0}, {1, 2, 3}})
	bad := x
	bad.ColInd = []int{2, 2, 1}
	dst := []float64{1, 2, 3}
	if m.FitCSR(bad) == nil || m.EvaluateCSRInto(dst, nil, nil, bad) == nil || m.EvaluateCSRInto(dst, nil, []int{1}, x) == nil || !slices.Equal(dst, []float64{1, 2, 3}) {
		t.Fatal("invalid CSR or destination")
	}
	if NewGaussianMixture(WithGMMCovariance(GMMFull)).FitCSR(x) == nil || NewGaussianMixture(WithGMMRegCovar(0)).FitCSR(x) == nil {
		t.Fatal("invalid covariance")
	}
	// The zero baseline dwarfs the residual at the first feature.
	rows := [][]float64{{1e12, 0}, {1e12, 2}}
	if err := m.FitCSR(olsCSR(rows)); err != nil {
		t.Fatal(err)
	}
	checkMixtureCSR(t, m, [][]float64{{1e12, 0}, {1e12, 1}, {1e12, 3}})
	if err := m.momentCSR(olsCSR([][]float64{{1e12, 0}, {0, 0}}), [][]float64{{1}, {1e-20}}, 0); err != nil {
		t.Fatal(err)
	}
	checkMixtureValues(t, m.cov[0], []float64{1e4 + 1e-6, 1e-6})
}

func BenchmarkMixtureCSR(b *testing.B) {
	for _, tc := range sparseMixtures {
		x, q := tc.sparseData()
		train, query := olsCSR(x), olsCSR(q)
		m := tc.model()
		if err := m.FitCSR(train); err != nil {
			b.Fatal(err)
		}
		for _, op := range []string{"denseFit", "fit", "denseEval", "eval"} {
			b.Run(tc.name+"/"+op, func(b *testing.B) {
				scores, p, l := make([]float64, tc.q), make([]float64, tc.k*tc.q), make([]int, tc.q)
				for b.Loop() {
					var err error
					switch op {
					case "denseFit":
						err = tc.model().Fit(x)
					case "fit":
						err = tc.model().FitCSR(train)
					case "denseEval":
						err = m.EvaluateInto(scores, p, l, q)
					case "eval":
						err = m.EvaluateCSRInto(scores, p, l, query)
					}
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestGMMCSRSeparated(t *testing.T) {
	for _, gap := range []float64{0, 1e-14, 745, 746, 747, math.Inf(1), math.NaN()} {
		for winner := range 8 {
			row := make([]float64, 8)
			for j := range row {
				row[j] = -gap
			}
			row[winner] = 0
			got := gmmOutputs{scores: []float64{-1}, labels: []int{-1}, probabilities: []float64{1, 2, 3, 4, 5, 6, 7, 8}}
			ok := got.finishSeparated(0, row)
			if ok != (gap > 746) {
				t.Fatalf("gap %g shortcut %t", gap, ok)
			}
			if !ok {
				continue
			}
			want := gmmOutputs{scores: make([]float64, 1), labels: make([]int, 1), probabilities: make([]float64, 8)}
			want.finish(0, row)
			if !slices.Equal(got.scores, want.scores) || !slices.Equal(got.labels, want.labels) || !slices.Equal(got.probabilities, want.probabilities) {
				t.Fatalf("gap %g winner %d", gap, winner)
			}
		}
	}
}
