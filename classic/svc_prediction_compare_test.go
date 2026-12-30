package classic

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Export complete predictions for the same held-out queries as the external
// solvers. Time batch scoring and classification separately from fitting.
func TestSVCPredictionReport(t *testing.T) {
	dir := os.Getenv("GOAI_SVC_PREDICTIONS")
	if dir == "" {
		t.Skip("run testdata/bench_svc_predict.py")
	}
	measure := func(run func() ([]float64, error)) ([]float64, int64) {
		var values []float64
		var elapsed []int64
		batch := 1
		for rep := range 6 {
			start := time.Now()
			var err error
			for range batch {
				values, err = run()
				if err != nil {
					t.Fatal(err)
				}
			}
			ns := time.Since(start).Nanoseconds()
			if rep == 0 {
				batch = min(4096, max(1, int(2_000_000/max(1, ns))))
			} else {
				elapsed = append(elapsed, ns/int64(batch))
			}
		}
		slices.Sort(elapsed)
		return values, elapsed[len(elapsed)/2]
	}
	for _, c := range svcFitCases(t) {
		if filepath.Base(c.Name) != c.Name {
			t.Fatalf("invalid fixture name %q", c.Name)
		}
		m := NewSVC(c.options(t)...)
		steps, err := m.fit(c.X, c.Y)
		if err != nil {
			t.Fatal(err)
		}
		labels, predictNS := measure(func() ([]float64, error) { return m.Predict(c.Query) })
		scores, scoreNS := measure(func() ([]float64, error) { return m.DecisionFunction(c.Query) })
		for i, v := range scores {
			want := m.classNeg
			if v >= 0 {
				want = m.classPos
			}
			if labels[i] != want {
				t.Fatalf("%s row %d label %g inconsistent with score %g", c.Name, i, labels[i], v)
			}
		}
		fmt.Printf("SVC_RESULT %s %d %d %d %d\n", c.Name, len(m.sv), steps, predictNS, scoreNS)
		data, err := json.Marshal(struct {
			Labels, Scores, Alpha, Dual []float64
			Bias                        float64
		}{labels, scores, m.Alphas(), m.DualCoef(), m.Intercept()})
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(dir, c.Name+".json"), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkSVCPrediction(b *testing.B) {
	for _, c := range svcFitCases(b) {
		m := NewSVC(c.options(b)...)
		if err := m.Fit(c.X, c.Y); err != nil {
			b.Fatal(err)
		}
		b.Run(c.Name, func(b *testing.B) {
			for _, op := range []struct {
				name string
				f    func([][]float64) ([]float64, error)
			}{{"predict", m.Predict}, {"scores", m.DecisionFunction}} {
				b.Run(op.name, func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						if _, err := op.f(c.Query); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		})
	}
}

func BenchmarkSVCSingleScore(b *testing.B) {
	for _, c := range svcFitCases(b) {
		m := NewSVC(c.options(b)...)
		if err := m.Fit(c.X, c.Y); err != nil {
			b.Fatal(err)
		}
		b.Run(c.Name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.DecisionFunction(c.Query[:1]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
