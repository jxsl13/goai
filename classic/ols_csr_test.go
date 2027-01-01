package classic

import (
	"math"
	"slices"
	"testing"
)

func TestOLSCSRParity(t *testing.T) {
	for _, tc := range []olsCase{{"diagonal", 513, 128, 63, true}, {"local", 515, 129, 19, true}, {"window", 513, 257, 17, true}, {"random", 511, 73, 71, true}, {"dense", 131, 23, 9, false}} {
		x, y, q := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		var a, b LinearRegression
		if err := a.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := b.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		close := func(got, want float64) {
			t.Helper()
			if !(math.Abs(got-want) <= 1e-10*(1+math.Abs(want))) {
				t.Fatalf("%s got %g want %g", tc.name, got, want)
			}
		}
		close(a.Intercept, b.Intercept)
		for i, w := range a.Coef {
			close(b.Coef[i], w)
		}
		clear(train.Values)
		for _, m := range []*LinearRegression{&a, &b} {
			expected, err := m.Predict(q)
			if err != nil {
				t.Fatal(err)
			}
			actual, err := m.PredictCSR(query)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range expected {
				close(actual[i], v)
			}
		}
	}
}

func TestOLSCSRReject(t *testing.T) {
	m := LinearRegression{Coef: []float64{1, 2}, Intercept: 7}
	y := []float64{1, 2, 3}
	for _, x := range []CSR{
		{Cols: 2},
		{2, []int{1, 1, 1, 1}, []int{0}, []float64{1}},
		{2, []int{0, 2, 1, 1}, []int{0}, []float64{1}},
		{2, []int{0, 1, -1, 1}, []int{0}, []float64{1}},
		{2, []int{0, 0, 0, 0}, []int{0}, []float64{1}},
		{2, []int{0, 1, 1, 1}, nil, []float64{1}},
		{2, []int{0, 1, 1, 1}, []int{-1}, []float64{1}},
		{2, []int{0, 1, 1, 1}, []int{2}, []float64{1}},
		{2, []int{0, 2, 2, 2}, []int{1, 0}, []float64{1, 1}},
		{2, []int{0, 2, 2, 2}, []int{0, 0}, []float64{1, 1}},
		{2, []int{0, 1, 1, 1}, []int{0}, []float64{math.NaN()}},
		{2, []int{0, 1, 1, 1}, []int{0}, []float64{math.Inf(-1)}},
	} {
		if _, err := m.PredictCSR(x); err == nil {
			t.Fatalf("predicted on invalid CSR %+v", x)
		}
		if err := m.FitCSR(x, y); err == nil {
			t.Fatalf("fit invalid CSR %+v", x)
		}
	}
	valid := CSR{2, []int{0, 0, 1, 2}, []int{0, 1}, []float64{1, 1}}
	for _, bad := range [][]float64{y[:2], {1, math.Inf(1), 2}} {
		if err := m.FitCSR(valid, bad); err == nil {
			t.Fatal("accepted invalid targets")
		}
	}
	for _, v := range []float64{0, math.MaxFloat64} {
		valid.Values[0] = v
		if err := m.FitCSR(valid, y); err == nil {
			t.Fatal("accepted singular or overflowed system")
		}
	}
	if m.Intercept != 7 || !slices.Equal(m.Coef, []float64{1, 2}) {
		t.Fatal("failed fit modified model")
	}
}

func TestOLSCSREmptyRows(t *testing.T) {
	var m LinearRegression
	if err := m.FitCSR(CSR{RowPtr: []int{0, 0, 0}}, []float64{2, 6}); err != nil {
		t.Fatal(err)
	}
	if math.Abs(m.Intercept-4) > 1e-12 || len(m.Coef) != 0 {
		t.Fatal(m)
	}
	if _, err := m.PredictCSR(CSR{Cols: 1, RowPtr: []int{0}}); err == nil {
		t.Fatal("accepted wrong width")
	}
	m.Coef = []float64{3, 5}
	x := CSR{2, []int{0, 0, 2}, []int{0, 1}, []float64{0, 1}}
	got, err := m.PredictCSR(x)
	if err != nil || !slices.Equal(got, []float64{m.Intercept, m.Intercept + 5}) {
		t.Fatal(got, err)
	}
}

// A diagonal design with one empty observation has a unique intercept
// and supports indices larger than the dense scanner's uint16 storage.
func TestOLSCSRWideIndices(t *testing.T) {
	const d = 65537
	x := CSR{Cols: d, RowPtr: make([]int, d+2), ColInd: make([]int, d), Values: make([]float64, d)}
	y := make([]float64, d+1)
	for i := range d {
		x.RowPtr[i+1] = i + 1
		x.ColInd[i] = i
		x.Values[i] = 1
		y[i] = float64(i % 7)
	}
	x.RowPtr[d+1] = d
	y[d] = 2
	var m LinearRegression
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	pred, err := m.PredictCSR(x)
	if err != nil || m.Intercept != 2 || !slices.Equal(pred, y) {
		t.Fatalf("wide fit failed, intercept %v error %v", m.Intercept, err)
	}
}
