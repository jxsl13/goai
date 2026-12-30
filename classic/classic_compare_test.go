package classic

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// TestClassicCompare exports the same float64 inputs for both libraries.
// File I/O, data generation and checking fitted parameters are untimed.
func TestClassicCompare(t *testing.T) {
	dir := os.Getenv("CLASSIC_COMPARE_DIR")
	if dir == "" {
		t.Skip("run via internal/benchcompare/classic_compare.py")
	}
	measure := func(name string, eps float64, fit func() error) {
		var times []int64
		for rep := range 10 {
			start := time.Now()
			err := fit()
			elapsed := time.Since(start).Nanoseconds()
			if err != nil {
				t.Fatal(err)
			}
			if rep > 0 {
				times = append(times, elapsed)
			}
		}
		slices.Sort(times)
		fmt.Printf("FIT_MEDIAN %s %g %d\n", name, eps, times[len(times)/2])
	}
	for _, tc := range densityCases {
		x, _ := spatialData(tc.n, tc.d)
		prefix := filepath.Join(dir, tc.name)
		perfWriteCSV(t, prefix+".csv", x, nil)
		var model *DBSCAN
		measure(tc.name, tc.eps, func() error {
			model = NewDBSCAN(WithDBSCANEps(tc.eps))
			_, err := model.Fit(x)
			return err
		})
		perfWriteCSV(t, prefix+".labels", nil, model.Labels())
		perfWriteCSV(t, prefix+".core", nil, model.CoreSampleIndices())
	}
	x, y := spatialData(4512, 20)
	queries := x[4000:]
	x, y = x[:4000], y[:4000]
	target := make([]float64, len(y))
	for i, c := range y {
		target[i] = float64(c)
	}
	write := func(name string, rows [][]float64) { perfWriteCSV(t, filepath.Join(dir, name), rows, nil) }
	write("features.csv", x)
	write("queries.csv", queries)
	var predicted []int
	measure("KNN-fit-query", 0, func() error {
		model := NewKNNClassifier(WithKNNK(5))
		if err := model.Fit(x, y); err != nil {
			return err
		}
		var err error
		predicted, err = model.Predict(queries)
		return err
	})
	perfWriteCSV(t, filepath.Join(dir, "predicted.csv"), nil, predicted)
	perfWriteCSV(t, filepath.Join(dir, "target.csv"), nil, y)
	var nb *GaussianNB
	measure("GaussianNB", 0, func() error { nb = NewGaussianNB(); return nb.Fit(x, y) })
	write("means.csv", nb.Theta())
	write("variance.csv", nb.Sigma())
	var ols LinearRegression
	measure("OLS", 0, func() error { ols = LinearRegression{}; return ols.Fit(x, target) })
	write("beta.csv", [][]float64{append(slices.Clone(ols.Coef), ols.Intercept)})
	var centers [][]float64
	var labels []int
	measure("KMeans", 0, func() error {
		var err error
		centers, labels, err = KMeans(x, x[:8], 300)
		return err
	})
	write("centers.csv", centers)
	perfWriteCSV(t, filepath.Join(dir, "clusters.csv"), nil, labels)

	// Give both libraries the same fitted distributions to isolate the
	// density evaluation from initialization and convergence differences.
	for _, cov := range []GMMCovariance{GMMDiag, GMMFull} {
		m := NewGaussianMixture(WithGMMComponents(8), WithGMMCovariance(cov), WithGMMMaxIter(20), WithGMMSeed(1))
		if err := m.Fit(x); err != nil {
			t.Fatal(err)
		}
		key := "GMM-" + cov.String()
		write(key+".weights", [][]float64{m.Weights})
		write(key+".means", m.Means)
		write(key+".cov", m.cov)
		var scores []float64
		var proba [][]float64
		measure(key+"-score", 0, func() error { var err error; scores, err = m.ScoreSamples(queries); return err })
		write(key+"-score", [][]float64{scores})
		measure(key+"-proba", 0, func() error { var err error; proba, err = m.PredictProba(queries); return err })
		write(key+"-proba", proba)
		measure(key+"-label", 0, func() error { var err error; predicted, err = m.Predict(queries); return err })
		perfWriteCSV(t, filepath.Join(dir, key+"-label"), nil, predicted)
	}
}
