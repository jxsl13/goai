package classic

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Both libraries receive exactly representable inputs, including for
// scikit-learn's float32 tree comparisons. The last rows are held out.
func ensembleFixture(n, d int) ([][]float64, []int, []float64) {
	rng := rand.New(rand.NewPCG(81, 516))
	x := make([][]float64, n)
	labels := make([]int, n)
	targets := make([]float64, n)
	for i := range x {
		row := make([]float64, d)
		for j := range row {
			row[j] = float64(float32(rng.NormFloat64()))
		}
		x[i] = row
		y := row[0] + .75*row[1] - .5*row[2] + .35*row[3]*row[4] + .1*rng.NormFloat64()
		if y > 0 {
			labels[i] = 1
		}
		targets[i] = y
	}
	return x, labels, targets
}

type ensembleEstimator[T int | float64] interface {
	Fit([][]float64, []T) error
	Predict([][]float64) ([]T, error)
}

func measureEnsemble[T int | float64](t *testing.T, name string, train, query [][]float64, target []T, build func() ensembleEstimator[T]) []float64 {
	t.Helper()
	var fit, predict []int64
	var got []T
	for rep := range 6 {
		start := time.Now()
		m := build()
		err := m.Fit(train, target)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		start = time.Now()
		got, err = m.Predict(query)
		scoreTime := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		if rep != 0 {
			fit = append(fit, elapsed.Nanoseconds())
			predict = append(predict, scoreTime.Nanoseconds())
		}
	}
	slices.Sort(fit)
	slices.Sort(predict)
	fmt.Printf("ENSEMBLE %s %d %d\n", name, fit[len(fit)/2], predict[len(predict)/2])
	out := make([]float64, len(got))
	for i, v := range got {
		out[i] = float64(v)
		if math.IsNaN(out[i]) || math.IsInf(out[i], 0) {
			t.Fatal("nonfinite prediction")
		}
	}
	return out
}

func TestEnsembleCompare(t *testing.T) {
	dir := os.Getenv("ENSEMBLE_COMPARE_DIR")
	if dir == "" {
		t.Skip("run via internal/benchcompare/ensemble_compare.py")
	}
	const n = 4000
	x, labels, targets := ensembleFixture(n+8192, 20)
	train, query := x[:n], x[n:]
	perfWriteCSV(t, filepath.Join(dir, "x.csv"), x, nil)
	perfWriteCSV(t, filepath.Join(dir, "classes.csv"), nil, labels)
	perfWriteCSV(t, filepath.Join(dir, "targets.csv"), [][]float64{targets}, nil)
	for _, kind := range []string{"tree", "forest", "boost", "hist"} {
		cls := measureEnsemble(t, kind+"-cls", train, query, labels[:n], func() ensembleEstimator[int] {
			switch kind {
			case "tree":
				return NewDecisionTreeClassifier(WithMaxDepth(12))
			case "forest":
				return NewRandomForestClassifier(WithNumTrees(100), WithForestMaxDepth(12), WithMaxFeatures(4), WithSeed(17))
			case "hist":
				return NewGradientBoostingClassifier(WithGBMHistogram(255))
			default:
				return NewGradientBoostingClassifier()
			}
		})
		reg := measureEnsemble(t, kind+"-reg", train, query, targets[:n], func() ensembleEstimator[float64] {
			switch kind {
			case "tree":
				return NewDecisionTreeRegressor(WithMaxDepth(12))
			case "forest":
				return NewRandomForestRegressor(WithNumTrees(100), WithForestMaxDepth(12), WithMaxFeatures(6), WithSeed(17))
			case "hist":
				return NewGradientBoostingRegressor(WithGBMHistogram(255))
			default:
				return NewGradientBoostingRegressor()
			}
		})
		perfWriteCSV(t, filepath.Join(dir, kind+"-cls.csv"), [][]float64{cls}, nil)
		perfWriteCSV(t, filepath.Join(dir, kind+"-reg.csv"), [][]float64{reg}, nil)
	}
}

// TestEnsembleSnapshot runs unchanged on the parent revision. Compare
// its binary output across revisions or worker counts. Include training
// losses and probabilities, which expose changes hidden by hard labels.
func TestEnsembleSnapshot(t *testing.T) {
	path := os.Getenv("ENSEMBLE_SNAPSHOT")
	if path == "" {
		t.Skip("set ENSEMBLE_SNAPSHOT to write a comparison file")
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	record := func(data []float64, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(f, binary.LittleEndian, data); err != nil {
			t.Fatal(err)
		}
	}
	labels := func(values []int, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range values {
			if err := binary.Write(f, binary.LittleEndian, int64(v)); err != nil {
				t.Fatalf("label %d: %v", i, err)
			}
		}
	}
	for _, n := range []int{31, 513, 1537} {
		const d = 9
		x, y, z := ensembleFixture(n+257, d)
		for i, row := range x {
			row[0] = math.Round(3 * row[0])
			if i%7 == 0 {
				copy(row, x[0])
			}
		}
		q := x[n:]
		for _, mf := range []int{2, d} {
			for _, crit := range []Criterion{Gini, Entropy} {
				opts := []ForestOption{WithSeed(47), WithNumTrees(11), WithForestCriterion(crit), WithMaxFeatures(mf)}
				m := NewRandomForestClassifier(opts...)
				if err := m.Fit(x[:n], y[:n]); err != nil {
					t.Fatal(err)
				}
				labels(m.Predict(q))
			}
			r := NewRandomForestRegressor(WithSeed(47), WithNumTrees(11), WithMaxFeatures(mf))
			if err := r.Fit(x[:n], z[:n]); err != nil {
				t.Fatal(err)
			}
			record(r.Predict(q))
		}
		for _, depth := range []int{1, 3, 5} {
			for _, bins := range []int{0, 32} {
				for _, frac := range []float64{1, .63} {
					opts := []GBMOption{WithGBMNEstimators(11), WithGBMMaxDepth(depth), WithGBMHistogram(bins), WithGBMSubsample(frac), WithGBMMinSamplesLeaf(3), WithGBMSeed(1)}
					m := NewGradientBoostingClassifier(opts...)
					if err := m.Fit(x[:n], y[:n]); err != nil {
						t.Fatal(err)
					}
					record(m.trainLoss, nil)
					record(m.PredictProba(q))
					labels(m.Predict(q))
					r := NewGradientBoostingRegressor(opts...)
					if err := r.Fit(x[:n], z[:n]); err != nil {
						t.Fatal(err)
					}
					record(r.trainLoss, nil)
					record(r.Predict(q))
				}
			}
		}
	}
}
