package classic

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

// TestCARTFitComparison is the Go worker for testdata/bench_cart_fit.py.
// All engines receive the same float64 features and held-out rows. Only
// estimator construction and Fit are timed.
func TestCARTFitComparison(t *testing.T) {
	path := os.Getenv("GOAI_CART_FIXTURE")
	if path == "" {
		t.Skip("set GOAI_CART_FIXTURE to compare tree fits")
	}
	repeats, err := strconv.Atoi(os.Getenv("GOAI_CART_REPEATS"))
	if err != nil || repeats < 1 {
		t.Fatal("GOAI_CART_REPEATS must be a positive integer")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	read := func(dst any) {
		t.Helper()
		if err := binary.Read(f, binary.LittleEndian, dst); err != nil {
			t.Fatal(err)
		}
	}
	var shape [3]uint32
	read(&shape)
	n, held, d := int(shape[0]), int(shape[1]), int(shape[2])
	flat := make([]float64, (n+held)*d)
	y := make([]float64, n+held)
	read(flat)
	read(y)
	x := make([][]float64, n+held)
	for i := range x {
		x[i] = flat[i*d : (i+1)*d]
	}
	mode := os.Getenv("GOAI_CART_CRITERION")
	var classifier *DecisionTreeClassifier
	var regressor *DecisionTreeRegressor
	var fit func() error
	switch mode {
	case "mse":
		fit = func() error {
			regressor = NewDecisionTreeRegressor(WithMaxDepth(12))
			return regressor.Fit(x[:n], y[:n])
		}
	case "gini", "entropy":
		criterion := Gini
		if mode == "entropy" {
			criterion = Entropy
		}
		labels := make([]int, n)
		for i := range labels {
			labels[i] = int(y[i])
		}
		fit = func() error {
			classifier = NewDecisionTreeClassifier(WithMaxDepth(12), WithCriterion(criterion))
			return classifier.Fit(x[:n], labels)
		}
	default:
		t.Fatalf("unexpected criterion %q", mode)
	}
	if err := fit(); err != nil {
		t.Fatal(err)
	}
	timings := make([]int64, repeats)
	for i := range timings {
		start := time.Now()
		err := fit()
		timings[i] = time.Since(start).Nanoseconds()
		if err != nil {
			t.Fatal(err)
		}
	}
	var root *cartNode
	var pred []float64
	if regressor != nil {
		root = regressor.root
		pred, err = regressor.Predict(x[n:])
	} else {
		root = classifier.root
		var labels []int
		labels, err = classifier.Predict(x[n:])
		pred = make([]float64, len(labels))
		for i, v := range labels {
			pred[i] = float64(v)
		}
	}
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	writeTreeDigest(h, root)
	out := struct {
		Timings     []int64
		Tree        string
		Predictions []float64
	}{timings, fmt.Sprintf("%x", h.Sum(nil)), pred}
	raw, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("CART_FIT %s\n", raw)
}

// The digest includes the topology, thresholds and predictions at all nodes.
func writeTreeDigest(h hash.Hash, n *cartNode) {
	if n == nil {
		h.Write([]byte{0})
		return
	}
	h.Write([]byte{1})
	fields := [4]uint64{uint64(n.feature), math.Float64bits(n.threshold), uint64(n.predClass), math.Float64bits(n.value)}
	_ = binary.Write(h, binary.LittleEndian, fields)
	if n.leaf {
		h.Write([]byte{1})
		return
	}
	h.Write([]byte{0})
	writeTreeDigest(h, n.left)
	writeTreeDigest(h, n.right)
}

// The first 4,000 rows reproduce the original scikit-learn training fixture.
func TestExportCARTFixture(t *testing.T) {
	dir := os.Getenv("GOAI_CART_EXPORT_DIR")
	if dir == "" {
		t.Skip("set GOAI_CART_EXPORT_DIR to export the historical fixture")
	}
	x, y := classificationBenchData(4512, 20, 3)
	perfWriteCSV(t, filepath.Join(dir, "x.csv"), x, nil)
	perfWriteCSV(t, filepath.Join(dir, "y.csv"), nil, y)
}
