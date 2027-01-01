package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func regTreeCSR(x [][]float64) CSR {
	a := CSR{Cols: len(x[0]), RowPtr: make([]int, len(x)+1)}
	for i, row := range x {
		for j, v := range row {
			if math.Float64bits(v) != 0 {
				a.ColInd = append(a.ColInd, j)
				a.Values = append(a.Values, v)
			}
		}
		a.RowPtr[i+1] = len(a.Values)
	}
	return a
}

func BenchmarkCSRRegTree(b *testing.B) {
	for _, tc := range sparseRegCases {
		x, y, _, _ := tc.data()
		train := regTreeCSR(x)
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRRegTree(t *testing.T) {
	exportSparseRegTree(t, func(m *DecisionTreeRegressor, x [][]float64, y []float64) error { return m.FitCSR(regTreeCSR(x), y) })
}

func TestRegressionTreeSparseParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 330))
	for trial := range 64 {
		n := []int{2, 17, 31, 32, 89, 129, 257, 513}[trial%8]
		d := 65 + rng.IntN(31)
		x, y := gmmRows(n, d), make([]float64, n)
		values := []float64{-3, -2, -1, -1e-7, -6e-8, math.Copysign(0, -1), 0, 1e-7, 1, 1 + 6e-8, 1 + 12e-8, 2, 3}
		for i, row := range x {
			for range 4 {
				row[rng.IntN(d)] = values[rng.IntN(len(values))]
			}
			if i%7 == 0 {
				row[0] = math.Copysign(0, -1)
			}
			if trial%3 == 0 {
				row[1] = float64(i%4 + 1)
			}
			if trial%2 == 0 {
				row[2] = row[1]
			}
			y[i] = rng.NormFloat64()
			switch trial / 8 {
			case 1:
				y[i] += 1e6
			case 2:
				y[i] = float64(i % 3)
			case 3:
				y[i] *= 1e141
			case 4:
				y[i] = row[1]*3 + row[0]
			case 5:
				if i%3 == 0 {
					y[i] = 0
				}
			}
		}
		m := NewDecisionTreeRegressor(WithMaxDepth(10), WithMinSamplesLeaf(1+rng.IntN(4)))
		b := cartBuilder{x: x, yf: y, cfg: m.cfg, regression: true}
		b.initColumns(n, d)
		want := b.build(0, n, 0)
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(m.root, want) {
			t.Fatalf("dense mismatch trial %d", trial)
		}
		train := regTreeCSR(x)
		if err := m.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		clear(train.Values)
		if !reflect.DeepEqual(m.root, want) {
			t.Fatalf("CSR mismatch trial %d", trial)
		}
		dense, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		labels, err := m.PredictCSR(regTreeCSR(x))
		if err != nil || !slices.Equal(dense, labels) {
			t.Fatal("query mismatch", err)
		}
	}
}

func TestRegressionTreeSparseValidation(t *testing.T) {
	m := NewDecisionTreeRegressor()
	x := CSR{Cols: 10000000, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{7, 7, 7}, Values: []float64{-1, 1, 2}}
	y := []float64{1, 2, 3, 4}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	if err := m.FitCSR(x, y[:1]); err == nil {
		t.Fatal("invalid dimensions")
	}
	if err := m.FitCSR(x, []float64{1, 2, 3, math.Inf(1)}); err == nil {
		t.Fatal("nonfinite target")
	}
	x.ColInd[0] = x.Cols
	if err := m.FitCSR(x, y); err == nil {
		t.Fatal("invalid column")
	}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("invalid query")
	}
	x.ColInd[0] = 7
	if pred, err := m.PredictCSR(x); err != nil || !slices.Equal(pred, y) {
		t.Fatal("failed refit", pred, err)
	}
	if _, err := m.PredictCSR(CSR{Cols: x.Cols, RowPtr: []int{0}}); err != nil {
		t.Fatal(err)
	}
}
