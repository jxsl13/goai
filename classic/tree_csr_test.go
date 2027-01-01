package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func BenchmarkCSRCART(b *testing.B) {
	for _, tc := range sparseTreeCases {
		x, y, _, _ := tc.data()
		csr := olsCSR(x)
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().FitCSR(csr, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRCART(t *testing.T) {
	exportSparseTree(t, func(m *DecisionTreeClassifier, x [][]float64, y []int) error { return m.FitCSR(olsCSR(x), y) })
}

func TestCARTSparseParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(871, 44))
	for trial := range 80 {
		n, d, k := 3+rng.IntN(81), 2+rng.IntN(20), 2+rng.IntN(8)
		if trial%17 == 0 {
			n, d = 259, 129
		}
		x := gmmRows(n, d)
		y := make([]int, n)
		vals := []float64{-math.MaxFloat64, -3, -1, -1e-7, -6e-8, 0, 6e-8, 1e-7, 1, 1 + 6e-8, 1 + 12e-8, 3, math.MaxFloat64}
		for i, row := range x {
			y[i] = rng.IntN(k)*5 - 13
			for range 4 {
				row[rng.IntN(d)] = vals[rng.IntN(len(vals))]
			}
			if trial%3 == 0 {
				row[0] = float64(1 + rng.IntN(5))
			}
			if trial%4 == 0 {
				row[1] = row[0]
			}
		}
		classes, ids := encodeLabels(y)
		for _, criterion := range []Criterion{Gini, Entropy} {
			m := NewDecisionTreeClassifier(WithCriterion(criterion), WithMinSamplesLeaf(1+rng.IntN(4)), WithMinSamplesSplit(2+rng.IntN(5)))
			ref := cartBuilder{x: x, yi: ids, nClasses: len(classes), cfg: m.cfg}
			ref.initColumns(n, d)
			want := ref.build(0, n, 0)
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(m.root, want) {
				t.Fatalf("dense mismatch trial %d criterion %d", trial, criterion)
			}
			csr := olsCSR(x)
			if err := m.FitCSR(csr, y); err != nil {
				t.Fatal(err)
			}
			clear(csr.Values)
			if !reflect.DeepEqual(m.root, want) {
				t.Fatalf("CSR mismatch trial %d criterion %d", trial, criterion)
			}
			dense, err := m.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			pred, err := m.PredictCSR(olsCSR(x))
			if err != nil || !slices.Equal(pred, dense) {
				t.Fatal("prediction mismatch", err)
			}
		}
	}
}

func TestCARTSparseValidation(t *testing.T) {
	m := NewDecisionTreeClassifier()
	x := CSR{Cols: 10000000, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{4, 4, 4}, Values: []float64{math.Copysign(0, -1), 1, 2}}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	y := []int{-1, -1, 4, 4}
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	pred, err := m.PredictCSR(x)
	if err != nil || !slices.Equal(pred, y) {
		t.Fatal(pred, err)
	}
	if _, err := m.PredictCSR(CSR{Cols: x.Cols, RowPtr: []int{0}}); err != nil {
		t.Fatal(err)
	}
	x.Values[0] = math.NaN()
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("nonfinite query")
	}
	if err := m.FitCSR(x, y); err == nil {
		t.Fatal("nonfinite training")
	}
	if err := m.FitCSR(x, y[:2]); err == nil {
		t.Fatal("wrong labels")
	}
	x.Values[0] = 0
	if pred, err = m.PredictCSR(x); err != nil || !slices.Equal(pred, y) {
		t.Fatal("failed refit", pred, err)
	}
}
