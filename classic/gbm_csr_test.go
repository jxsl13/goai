package classic

import (
	"fmt"
	"math"
	"os"
	"reflect"
	"slices"
	"testing"
)

func BenchmarkCSRBoost(b *testing.B)     { benchmarkCSRBoost(b, false) }
func BenchmarkCSRHistogram(b *testing.B) { benchmarkCSRBoost(b, true) }

func benchmarkCSRBoost(b *testing.B, hist bool) {
	for _, tc := range sparseBoostCases {
		x, y, l, _, _, _ := tc.input()
		train := regTreeCSR(x)
		opts := tc.opts(hist)
		b.Run(tc.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingRegressor(opts...).FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingClassifier(opts...).FitCSR(train, l); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRBoost(t *testing.T)     { exportCSRBoost(t, false) }
func TestExportCSRHistogram(t *testing.T) { exportCSRBoost(t, true) }

func exportCSRBoost(t *testing.T, hist bool) {
	dir := os.Getenv("GOAI_BOOST_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_BOOST_SPARSE to export")
	}
	for _, tc := range sparseBoostCases {
		x, y, l, q, z, truth := tc.input()
		train, query := regTreeCSR(x), regTreeCSR(q)
		reg, cls := NewGradientBoostingRegressor(tc.opts(hist)...), NewGradientBoostingClassifier(tc.opts(hist)...)
		if err := reg.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		if err := cls.FitCSR(train, l); err != nil {
			t.Fatal(err)
		}
		clear(train.Values)
		pred, err := reg.PredictCSR(query)
		if err != nil {
			t.Fatal(err)
		}
		proba, err := cls.PredictProbaCSR(query)
		if err != nil {
			t.Fatal(err)
		}
		checkBoostQueries(t, reg, cls, q)
		writeBoostExport(t, dir, tc, x, q, y, z, l, truth, pred, proba, reg, cls)
	}
}

func checkBoostQueries(t testing.TB, reg *GradientBoostingRegressor, cls *GradientBoostingClassifier, q [][]float64) {
	t.Helper()
	query := regTreeCSR(q)
	want, err := reg.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reg.PredictCSR(query)
	if err != nil || !slices.Equal(got, want) {
		t.Fatal("regression query mismatch", err)
	}
	want, err = cls.PredictProba(q)
	if err != nil {
		t.Fatal(err)
	}
	got, err = cls.PredictProbaCSR(query)
	if err != nil || !slices.Equal(got, want) {
		t.Fatal("probability mismatch", err)
	}
	a, err := cls.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	b, err := cls.PredictCSR(query)
	if err != nil || !slices.Equal(a, b) {
		t.Fatal("label mismatch", err)
	}
}

func TestGBMCSRParity(t *testing.T) {
	for _, shape := range [][2]int{{17, 13}, {127, 35}, {511, 64}, {512, 97}, {1031, 128}, {65, 2051}} {
		n, d := shape[0], shape[1]
		x, y, l, q, _, _ := (sparseBoostCase{sparseRegCase{"quantized", n, d, 5, 3}, 7, .7, false}).input()
		for i, r := range x {
			if i%7 == 0 {
				r[0] = math.Copysign(0, -1)
			}
			if i%4 == 0 {
				r[d-1] = 1
			}
		}
		for _, cfg := range [][2]int{{0, 3}, {0, 5}, {2, 2}, {16, 9}, {255, 3}, {1024, 4}} {
			opts := []GBMOption{WithGBMHistogram(cfg[0]), WithGBMMaxDepth(cfg[1]), WithGBMNEstimators(5), WithGBMMinSamplesLeaf(2), WithGBMSubsample(.7), WithGBMSeed(17), WithGBMNewtonLeaves()}
			a, b := NewGradientBoostingRegressor(opts...), NewGradientBoostingRegressor(opts...)
			c, e := NewGradientBoostingClassifier(opts...), NewGradientBoostingClassifier(opts...)
			train := regTreeCSR(x)
			if err := a.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			if err := b.FitCSR(train, y); err != nil {
				t.Fatal(err)
			}
			if err := c.Fit(x, l); err != nil {
				t.Fatal(err)
			}
			if err := e.FitCSR(train, l); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(a, b) || !reflect.DeepEqual(c, e) {
				t.Fatalf("fit mismatch %v %v reg %v cls %v", shape, cfg, reflect.DeepEqual(a, b), reflect.DeepEqual(c, e))
			}
			clear(train.Values)
			for _, count := range []int{1, 3, 33, 513} {
				checkBoostQueries(t, b, e, q[:count])
			}
		}
	}
}

func TestGBMCSRWide(t *testing.T) {
	const width = 10000000
	for _, bins := range []int{0, 16, 255} {
		for _, depth := range []int{3, 5} {
			x := CSR{Cols: width, RowPtr: []int{0}}
			dense := gmmRows(533, 3)
			y, l := make([]float64, len(dense)), make([]int, len(dense))
			for i, r := range dense {
				if i%7 == 0 {
					r[1] = math.Copysign(0, -1)
				}
				if i%5 != 0 {
					r[2] = float64(i%13) - 5
				}
				for j, f := range []int{0, 4, width - 1} {
					if math.Float64bits(r[j]) != 0 {
						x.Values = append(x.Values, r[j])
						x.ColInd = append(x.ColInd, f)
					}
				}
				x.RowPtr = append(x.RowPtr, len(x.Values))
				y[i] = r[2] * 2
				if y[i] > 3 {
					l[i] = 1
				}
			}
			opts := []GBMOption{WithGBMHistogram(bins), WithGBMMaxDepth(depth), WithGBMSubsample(.75), WithGBMNEstimators(8), WithGBMSeed(37)}
			a, b := NewGradientBoostingRegressor(opts...), NewGradientBoostingRegressor(opts...)
			c, e := NewGradientBoostingClassifier(opts...), NewGradientBoostingClassifier(opts...)
			if err := a.Fit(dense, y); err != nil {
				t.Fatal(err)
			}
			if err := b.FitCSR(x, y); err != nil {
				t.Fatal(err)
			}
			if err := c.Fit(dense, l); err != nil {
				t.Fatal(err)
			}
			if err := e.FitCSR(x, l); err != nil {
				t.Fatal(err)
			}
			want, err := a.Predict(dense)
			if err != nil {
				t.Fatal(err)
			}
			got, err := b.PredictCSR(x)
			if err != nil || !slices.Equal(want, got) || !slices.Equal(a.trainLoss, b.trainLoss) {
				t.Fatalf("wide regression bins=%d depth=%d", bins, depth)
			}
			want, err = c.PredictProba(dense)
			if err != nil {
				t.Fatal(err)
			}
			got, err = e.PredictProbaCSR(x)
			if err != nil || !slices.Equal(want, got) || !slices.Equal(c.trainLoss, e.trainLoss) {
				t.Fatalf("wide classification bins=%d depth=%d", bins, depth)
			}
		}
	}
}

func TestGBMCSRBinary(t *testing.T) {
	x := gmmRows(513, 33)
	y := make([]int, len(x))
	for i, r := range x {
		if i%4 != 0 {
			r[0] = 1
		}
		if i%5 == 1 {
			r[8] = 1
		}
		r[3] = 1
		y[i] = i % 2
	}
	for _, bins := range []int{0, 2, 3, 7, 255} {
		opts := []GBMOption{WithGBMHistogram(bins), WithGBMNEstimators(6), WithGBMSubsample(.7), WithGBMNewtonLeaves()}
		a, b := NewGradientBoostingClassifier(opts...), NewGradientBoostingClassifier(opts...)
		if err := a.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := b.FitCSR(regTreeCSR(x), y); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(a, b) {
			t.Fatal("binary histogram mismatch", bins)
		}
	}
}

func TestGBMCSRValidation(t *testing.T) {
	x := CSR{Cols: 2, RowPtr: []int{0, 1, 1, 2}, ColInd: []int{0, 1}, Values: []float64{-2, 3}}
	m := NewGradientBoostingClassifier(WithGBMNEstimators(4))
	r := NewGradientBoostingRegressor(WithGBMNEstimators(0))
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if _, err := r.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, []int{1, 0, 1}); err != nil {
		t.Fatal(err)
	}
	if err := r.FitCSR(x, []float64{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	if values, err := r.PredictCSR(x); err != nil || !slices.Equal(values, []float64{2, 2, 2}) {
		t.Fatal(values, err)
	}
	if err := r.FitCSR(x, []float64{1, 2, math.NaN()}); err == nil {
		t.Fatal("invalid targets")
	}
	if err := m.FitCSR(x, []int{0, 1}); err == nil {
		t.Fatal("mismatched lengths")
	}
	bad := x
	bad.Cols = 3
	if err := m.FitCSR(bad, []int{0, 1, 2}); err == nil {
		t.Fatal("invalid class")
	}
	if _, err := m.PredictProbaCSR(bad); err == nil {
		t.Fatal("wrong width")
	}
	bad = x
	bad.ColInd = []int{2, 1}
	if err := m.FitCSR(bad, []int{0, 1, 1}); err == nil {
		t.Fatal("invalid feature")
	}
	if _, err := m.PredictCSR(bad); err == nil {
		t.Fatal("invalid query")
	}
	if _, err := m.PredictCSR(x); err != nil {
		t.Fatal("failed refit", err)
	}
	if labels, err := m.PredictCSR(CSR{Cols: 2, RowPtr: []int{0}}); err != nil || len(labels) != 0 {
		t.Fatal(labels, err)
	}
}

// Hold the number and order of populated features fixed and add
// empty columns between them without allocating a dense input.
func BenchmarkGBMCSRWidth(b *testing.B) {
	tc := sparseBoostCases[2]
	x, y, _, _, _, _ := tc.input()
	for _, width := range []int{4096, 1000000, 10000000} {
		train := regTreeCSR(x)
		train.Cols = width
		for j, col := range train.ColInd {
			train.ColInd[j] = col * ((width - 1) / (tc.d - 1))
		}
		for _, kind := range []string{"exact", "hist"} {
			opts := tc.opts(kind == "hist")
			b.Run(fmt.Sprintf("%s/%d", kind, width), func(b *testing.B) {
				for b.Loop() {
					if err := NewGradientBoostingRegressor(opts...).FitCSR(train, y); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
