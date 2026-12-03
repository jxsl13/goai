package classic

import (
	"os"
	"path/filepath"
	"testing"
)

const knnTrainingRows = 4000

func knnComparisonData() ([][]float64, []int) {
	x, y := classificationBenchData(knnTrainingRows+512, 20, 3)
	// Give some neighbours a different label so that comparing vote shares
	// also detects differences within a cluster.
	for i := 0; i < len(y); i += 7 {
		y[i] = (y[i] + 1) % 3
	}
	return x, y
}

// TestExportKNNComparison supplies identical float64 data and Go predictions
// to the external scikit-learn comparison.
func TestExportKNNComparison(t *testing.T) {
	dir := os.Getenv("GOAI_KNN_COMPARE_DIR")
	if dir == "" {
		t.Skip("run testdata/bench_knn.py to supply the comparison directory")
	}
	x, y := knnComparisonData()
	m := NewKNNClassifier()
	if err := m.Fit(x[:knnTrainingRows], y[:knnTrainingRows]); err != nil {
		t.Fatal(err)
	}
	query := x[knnTrainingRows:]
	pred, err := m.Predict(query)
	if err != nil {
		t.Fatal(err)
	}
	proba, err := m.PredictProba(query)
	if err != nil {
		t.Fatal(err)
	}
	perfWriteCSV(t, filepath.Join(dir, "x.csv"), x, nil)
	perfWriteCSV(t, filepath.Join(dir, "y.csv"), nil, y)
	perfWriteCSV(t, filepath.Join(dir, "pred.csv"), nil, pred)
	perfWriteCSV(t, filepath.Join(dir, "proba.csv"), proba, nil)
}

func BenchmarkKNNHeldOut(b *testing.B) {
	x, y := knnComparisonData()
	train, labels, query := x[:knnTrainingRows], y[:knnTrainingRows], x[knnTrainingRows:]
	fit := func(b *testing.B) *KNNClassifier {
		m := NewKNNClassifier()
		if err := m.Fit(train, labels); err != nil {
			b.Fatal(err)
		}
		return m
	}
	predict := func(b *testing.B, m *KNNClassifier) {
		if _, err := m.Predict(query); err != nil {
			b.Fatal(err)
		}
	}
	b.Run("Fit", func(b *testing.B) {
		fit(b)
		for b.Loop() {
			fit(b)
		}
	})
	b.Run("Predict", func(b *testing.B) {
		m := fit(b)
		predict(b, m)
		for b.Loop() {
			predict(b, m)
		}
	})
	b.Run("FitPredict", func(b *testing.B) {
		predict(b, fit(b))
		for b.Loop() {
			predict(b, fit(b))
		}
	})
}
