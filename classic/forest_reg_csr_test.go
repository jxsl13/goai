package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func BenchmarkCSRRegForest(b *testing.B) {
	for _, tc := range sparseRegForestCases {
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

func TestExportCSRRegForest(t *testing.T) {
	exportSparseRegForest(t, func(m *RandomForestRegressor, x [][]float64, y []float64) error { return m.FitCSR(regTreeCSR(x), y) })
}

func TestRegForestSparseParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 330))
	for trial := range 32 {
		n := []int{17, 31, 32, 89, 129, 197, 225, 323}[trial%8]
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
				y[i] = row[1]*3 + row[0]
			}
		}
		train := regTreeCSR(x)
		cols := newForestColumns(train)
		cols.negative = csrNegativeZeros(train)
		for _, features := range []int{1, 13, d / 3, d} {
			cfg := defaultTreeConfig(true)
			cfg.maxFeatures = features
			cfg.maxDepth = []int{-1, 1, 4, 9}[trial%4]
			cfg.minSamplesLeaf = 1 + rng.IntN(4)
			reg := cols.regBuilder(cfg, nil, y, train)
			for round := range 3 {
				sample := make([]int, n)
				for i := range sample {
					sample[i] = rng.IntN(n)
				}
				seed := rng.Uint64()
				rows, targets := new(gatherBuf).takeFloat(x, y, sample)
				ref := cartBuilder{x: rows, yf: targets, regression: true, cfg: cfg, sample: sample, rng: &lcg{state: nonzero(seed)}}
				want := ref.buildForestTree(n, d)
				var got forestTree
				if features == d {
					got = bootstrapRegTree(train, nil, y, sample, cfg)
				} else {
					got = reg.build(sample, seed)
					if ref.rng.state != reg.rng.state {
						t.Fatal("random sequence changed")
					}
				}
				if !slices.Equal(got, want) {
					t.Fatalf("tree mismatch trial %d round %d features %d", trial, round, features)
				}
			}
			reg.release()
		}
		m := NewRandomForestRegressor(WithNumTrees(8), WithForestMaxDepth(7), WithSeed(int64(trial)))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		want := m.trees
		if err := m.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		clear(train.Values)
		if !reflect.DeepEqual(m.trees, want) {
			t.Fatalf("fit mismatch %d", trial)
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

func TestRegForestSparseQueries(t *testing.T) {
	for _, d := range []int{65, 521, 2049, 77} {
		x, y, q, _ := (sparseRegCase{"topics", 257, d, 5, 8}).data()
		m := NewRandomForestRegressor(WithNumTrees(17), WithSeed(47), WithForestMaxDepth(5), WithMaxFeatures(17))
		if err := m.FitCSR(regTreeCSR(x), y); err != nil {
			t.Fatal(err)
		}
		clear(q[35])
		for _, n := range []int{0, 1, 31, 32, 33, 127, 997} {
			want, err := m.Predict(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			input := regTreeCSR(q)
			input.RowPtr = input.RowPtr[:n+1]
			input.Values = input.Values[:input.RowPtr[n]]
			input.ColInd = input.ColInd[:len(input.Values)]
			got, err := m.PredictCSR(input)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("d=%d n=%d: %v", d, n, err)
			}
		}
	}
}

func TestRegForestSparseValidation(t *testing.T) {
	m := NewRandomForestRegressor(WithNumTrees(3), WithMaxFeatures(4))
	x := CSR{Cols: 10000000, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{7, 7, 7}, Values: []float64{-1, 1, 2}}
	y := []float64{1, 2, 3, 4}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	want, err := m.PredictCSR(x)
	if err != nil {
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
	if pred, err := m.PredictCSR(x); err != nil || !slices.Equal(pred, want) {
		t.Fatal("failed refit", pred, err)
	}
}

func BenchmarkRegForestQueryCSR(b *testing.B) {
	for _, tc := range sparseRegForestCases {
		x, y, q, _ := tc.data()
		m := tc.model()
		if err := m.FitCSR(regTreeCSR(x), y); err != nil {
			b.Fatal(err)
		}
		query := regTreeCSR(q)
		want, err := m.Predict(q)
		if err != nil {
			b.Fatal(err)
		}
		got, err := m.PredictCSR(query)
		if err != nil || !slices.Equal(got, want) {
			b.Fatal("query mismatch", tc.name, err)
		}
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// When a node has no implicit zeros, a cut can be admissible across
// signs even though neither side is far enough from zero on its own.
// An out-of-bag entry in the gap must not suppress the cut.
func TestRegForestSparseCrossZero(t *testing.T) {
	x := [][]float64{{-6e-8, 0}, {6e-8, 0}, {-1e-8, 0}, {0, 0}}
	train := regTreeCSR(x)
	cols := newForestColumns(train)
	cfg := defaultTreeConfig(true)
	cfg.maxFeatures = 1
	cfg.minSamplesLeaf = 2
	r := cols.regBuilder(cfg, nil, []float64{-1, 1, 0, 0}, train)
	defer r.release()
	r.counts[0], r.counts[1] = 2, 2
	if v := r.estimate(cols.column(0), 4, 0, 4); v != 0 {
		t.Fatalf("missing cut across zero: %g", v)
	}
	r.counts[3] = 1
	if v := r.estimate(cols.column(0), 5, 0, 4); !math.IsInf(v, 1) {
		t.Fatalf("accepted near tie with implicit zero: %g", v)
	}
}
