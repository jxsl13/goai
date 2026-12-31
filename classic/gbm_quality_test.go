package classic

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Shared fixtures for internal/benchcompare/boost_quality.py.
type boostData struct {
	Name  string
	X     [][]float64
	Y     []int
	Train int
}

type boostResult struct {
	Case, Kind, Leaves string
	Rounds             int
	FitNS, PredictNS   int64
	Prob               []float64
}

func TestBoostQuality(t *testing.T) {
	dir := os.Getenv("GOAI_BOOST_DIR")
	if dir == "" {
		t.Skip("run internal/benchcompare/boost_quality.py")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []boostData
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	x, y, _ := ensembleFixture(4000+8192, 20)
	cases = append(cases, boostData{"synthetic", x, y, 4000})
	write := func(name string, v any) {
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("shared.json", cases)
	var results []boostResult
	for _, tc := range cases {
		for _, bins := range []int{0, 255} {
			for _, rounds := range []int{30, 100} {
				for _, newton := range []bool{false, true} {
					opts := []GBMOption{WithGBMHistogram(bins), WithGBMNEstimators(rounds), WithGBMSeed(17)}
					kind, leaves := "boost", "mean"
					if bins > 0 {
						kind = "hist"
					}
					if newton {
						opts = append(opts, WithGBMNewtonLeaves())
						leaves = "newton"
					}
					var fit, pred []int64
					var probs []float64
					for rep := range 6 {
						start := time.Now()
						m := NewGradientBoostingClassifier(opts...)
						if err := m.Fit(tc.X[:tc.Train], tc.Y[:tc.Train]); err != nil {
							t.Fatal(err)
						}
						ft := time.Since(start)
						start = time.Now()
						p, err := m.PredictProba(tc.X[tc.Train:])
						pt := time.Since(start)
						if err != nil {
							t.Fatal(err)
						}
						if rep > 0 {
							if !slices.Equal(p, probs) {
								t.Fatal("non-deterministic probabilities")
							}
							fit = append(fit, ft.Nanoseconds())
							pred = append(pred, pt.Nanoseconds())
						}
						probs = p
					}
					slices.Sort(fit)
					slices.Sort(pred)
					results = append(results, boostResult{tc.Name, kind, leaves, rounds, fit[2], pred[2], probs})
				}
			}
		}
	}
	write("go.json", results)
}
