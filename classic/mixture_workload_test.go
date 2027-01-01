package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type mixtureCase struct {
	name       string
	n, d, k, q int
	cov        GMMCovariance
	gap        float64
}

var mixtureCases = []mixtureCase{
	{"single", 2048, 32, 1, 1024, GMMFull, 0},
	{"diag", 4096, 20, 4, 2048, GMMDiag, .5},
	{"multi", 2048, 64, 8, 1024, GMMDiag, .25},
	{"wide", 2048, 128, 4, 1024, GMMDiag, .4},
	{"small", 1027, 5, 3, 259, GMMFull, .75},
	{"full", 2048, 24, 4, 1024, GMMFull, .4},
	{"odd", 1027, 33, 5, 257, GMMFull, .3},
	{"dense", 4096, 64, 4, 1024, GMMFull, .22},
	{"separated", 2048, 32, 8, 1024, GMMFull, 16},
	{"paired", 4096, 32, 8, 1024, GMMFull, 16},
	{"islands", 4096, 64, 16, 1024, GMMDiag, 16},
}

func (tc mixtureCase) data() ([][]float64, [][]float64) {
	rng := rand.New(rand.NewPCG(435, 13))
	centers := gmmRows(tc.k, tc.d)
	for _, center := range centers {
		for i := range center {
			center[i] = rng.NormFloat64() * tc.gap
		}
	}
	// Nearby pairs with a large gap between groups produce both soft
	// assignments and exact zeros in the same responsibility matrix.
	if tc.name == "paired" || tc.name == "islands" {
		for c := 1; c < tc.k; c += 2 {
			for j, v := range centers[c-1] {
				centers[c][j] = v + .22*rng.NormFloat64()
			}
		}
	}
	x := gmmRows(tc.n+tc.q, tc.d)
	for i, row := range x {
		for j := range row {
			row[j] = centers[i%tc.k][j] + rng.NormFloat64()
		}
	}
	return x[:tc.n], x[tc.n:]
}
func (tc mixtureCase) model() *GaussianMixture {
	return NewGaussianMixture(WithGMMComponents(tc.k), WithGMMCovariance(tc.cov), WithGMMMaxIter(8), WithGMMSeed(1))
}
func BenchmarkMixtureWorkload(b *testing.B) {
	for _, tc := range mixtureCases {
		x, q := tc.data()
		m := tc.model()
		if err := m.Fit(x); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/score", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.ScoreSamples(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProba(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/labels", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportMixture(t *testing.T) {
	dir := os.Getenv("GOAI_MIXTURE_DIR")
	if dir == "" {
		t.Skip("set GOAI_MIXTURE_DIR to export")
	}
	for _, tc := range mixtureCases {
		x, q := tc.data()
		m := tc.model()
		if err := m.Fit(x); err != nil {
			t.Fatal(err)
		}
		scores, err := m.ScoreSamples(q)
		if err != nil {
			t.Fatal(err)
		}
		prob, err := m.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		labels, err := m.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		// Require the single-pass outputs to match all three public calls
		// before the external driver times either version.
		a, b, l := make([]float64, tc.q), make([]float64, tc.q*tc.k), make([]int, tc.q)
		if err := m.EvaluateInto(a, b, l, q); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, scores) || !slices.Equal(l, labels) {
			t.Fatalf("%s combined scores or labels differ", tc.name)
		}
		for i, row := range prob {
			if !slices.Equal(row, b[i*tc.k:][:tc.k]) {
				t.Fatalf("%s combined probabilities differ at %d", tc.name, i)
			}
		}
		writeMixture(t, dir, tc, m, x, q, prob, scores, labels)
	}
}

func writeMixture(t *testing.T, dir string, tc mixtureCase, m *GaussianMixture, x, q, prob [][]float64, scores []float64, labels []int) {
	f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
	if err != nil {
		t.Fatal(err)
	}
	write := func(v []float64) {
		if err := binary.Write(f, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	write([]float64{float64(tc.n), float64(tc.d), float64(tc.k), float64(tc.q), float64(len(m.llHistory))})
	for _, matrix := range [][][]float64{x, q, m.Means, m.cov, prob} {
		for _, row := range matrix {
			write(row)
		}
	}
	write(m.Weights)
	write(scores)
	write(m.llHistory)
	for _, v := range labels {
		write([]float64{float64(v)})
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestExportMixtureCSR(t *testing.T) {
	dir := os.Getenv("GOAI_MIXTURE_DIR")
	if dir == "" {
		t.Skip("set GOAI_MIXTURE_DIR to export")
	}
	for _, tc := range sparseMixtures {
		x, q := tc.sparseData()
		m := tc.model()
		if err := m.FitCSR(olsCSR(x)); err != nil {
			t.Fatal(err)
		}
		scores, p, labels := make([]float64, tc.q), make([]float64, tc.q*tc.k), make([]int, tc.q)
		if err := m.EvaluateCSRInto(scores, p, labels, olsCSR(q)); err != nil {
			t.Fatal(err)
		}
		writeMixture(t, dir, tc, m, x, q, [][]float64{p}, scores, labels)

		// Export the point immediately before the first E-step so a
		// reference fit can separate initialization from EM differences.
		init := tc.model()
		init.cfg.maxIter = 0
		if err := init.FitCSR(olsCSR(x)); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, tc.name+".init"))
		if err != nil {
			t.Fatal(err)
		}
		for _, rows := range [][][]float64{{init.Weights}, init.Means, init.cov} {
			for _, row := range rows {
				if err := binary.Write(f, binary.LittleEndian, row); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
