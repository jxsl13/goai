package classic

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// The external comparison creates these fixtures once for every solver.
type svcFitCase struct {
	Name, Kernel string
	C, Gamma     float64
	X, Query     [][]float64
	Y, QueryY    []float64
}

func svcFitCases(t testing.TB) []svcFitCase {
	t.Helper()
	path := os.Getenv("GOAI_SVC_CASES")
	if path == "" {
		t.Skip("run testdata/bench_svc_working_sets.py")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases []svcFitCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	return cases
}

func (c svcFitCase) options(t testing.TB) []SVMOption {
	t.Helper()
	k, ok := map[string]SVMKernel{"linear": SVMKernelLinear, "poly": SVMKernelPoly, "rbf": SVMKernelRBF}[c.Kernel]
	if !ok {
		t.Fatalf("unknown comparison kernel %q", c.Kernel)
	}
	return []SVMOption{WithSVMKernel(k), WithSVMC(c.C), WithSVMGamma(c.Gamma)}
}

func TestExportSVCScorecard(t *testing.T) {
	path := os.Getenv("GOAI_SVC_SCORECARD")
	if path == "" {
		t.Skip("run the SVC comparison to export the fixed scorecard")
	}
	x, y := svmBenchData(4256, 20)
	for i := range y {
		y[i] = 2*y[i] - 1
	}
	c := svcFitCase{Name: "scorecard-rbf", Kernel: "rbf", C: 1, X: x[:4000], Y: y[:4000], Query: x[4000:], QueryY: y[4000:]}
	m := NewSVC()
	if err := m.Fit(c.X, c.Y); err != nil {
		t.Fatal(err)
	}
	c.Gamma = m.Gamma()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = json.NewEncoder(f).Encode(c); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
}

// Fit retains support vectors in input order. For identical labelled
// rows, either copy gives the same dual contribution and kernel row.
func svcTrainingAlphas(t *testing.T, m *SVC, x [][]float64, y []float64) []float64 {
	t.Helper()
	alphas := make([]float64, len(y))
	j := 0
	for i, row := range x {
		if j < len(m.sv) && y[i] == m.svY[j] && slices.Equal(row, m.sv[j]) {
			alphas[i] = m.svAlpha[j]
			j++
		}
	}
	if j != len(m.sv) {
		t.Fatal("incomplete support vector export")
	}
	return alphas
}

func TestSVCWorkingSetReport(t *testing.T) {
	out := os.Getenv("GOAI_SVC_OUTPUT")
	if out == "" {
		t.Skip("run the SVC comparison to export fitted decisions")
	}
	for _, c := range svcFitCases(t) {
		m := NewSVC(c.options(t)...)
		steps, err := m.fit(c.X, c.Y)
		if err != nil {
			t.Fatal(err)
		}
		train, err := m.DecisionFunction(c.X)
		if err != nil {
			t.Fatal(err)
		}
		held, err := m.DecisionFunction(c.Query)
		if err != nil {
			t.Fatal(err)
		}
		alphas := svcTrainingAlphas(t, m, c.X, c.Y)
		report := struct {
			Steps                    int
			Alpha, Training, HeldOut []float64
			Intercept                float64
		}{steps, alphas, train, held, m.Intercept()}
		f, err := os.Create(filepath.Join(out, c.Name+".json"))
		if err != nil {
			t.Fatal(err)
		}
		if err = json.NewEncoder(f).Encode(report); err != nil {
			t.Fatal(err)
		}
		if err = f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkSVCWorkingSets(b *testing.B) {
	for _, c := range svcFitCases(b) {
		b.Run(c.Name, func(b *testing.B) {
			opts := c.options(b)
			b.ReportAllocs()
			for b.Loop() {
				m := NewSVC(opts...)
				if err := m.Fit(c.X, c.Y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
