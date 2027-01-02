package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func BenchmarkCSRForest(b *testing.B) {
	for _, tc := range sparseForestCases {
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

func TestExportCSRForest(t *testing.T) {
	exportSparseForest(t, func(m *RandomForestClassifier, x [][]float64, y []int) error { return m.FitCSR(olsCSR(x), y) })
}

func TestForestSparseParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 931))
	for trial := range 18 {
		n, d, k := 137+rng.IntN(81), 64+rng.IntN(32), 2+rng.IntN(8)
		x := gmmRows(n, d)
		y := make([]int, n)
		vals := []float64{-3, -1, -1e-7, -6e-8, 0, 6e-8, 1e-7, 1, 1 + 6e-8, 1 + 12e-8, 3}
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
			cfg := defaultTreeConfig(false)
			cfg.criterion = criterion
			cfg.minSamplesLeaf = 1 + rng.IntN(4)
			cfg.maxDepth = []int{-1, 1, 4, 9}[trial%4]
			columns := newForestColumns(olsCSR(x))
			for _, features := range []int{1, 8, d} {
				cfg.maxFeatures = features
				b := columns.builder(cfg, ids, len(classes))
				for round := range 3 {
					sample := make([]int, n)
					for i := range sample {
						sample[i] = rng.IntN(n)
					}
					seed := rng.Uint64()
					rows, labels := new(gatherBuf).take(x, ids, sample)
					ref := cartBuilder{x: rows, yi: labels, nClasses: len(classes), cfg: cfg, sample: sample, rng: &lcg{state: nonzero(seed)}}
					want := ref.buildForestTree(n, d)
					got := b.build(sample, seed)
					if !slices.Equal(got, want) || ref.rng.state != b.rng.state {
						t.Fatalf("trial %d round %d criterion %v features %d: changed tree", trial, round, criterion, features)
					}
				}
				b.release()
			}
			m := NewRandomForestClassifier(WithNumTrees(8), WithForestCriterion(criterion), WithForestMaxDepth(cfg.maxDepth), WithSeed(int64(trial)))
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			want := m.trees
			csr := olsCSR(x)
			if err := m.FitCSR(csr, y); err != nil {
				t.Fatal(err)
			}
			clear(csr.Values)
			if !reflect.DeepEqual(m.trees, want) {
				t.Fatalf("fit mismatch %d", trial)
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

func TestForestSparseWide(t *testing.T) {
	const d = 1 << 21
	cfg := defaultTreeConfig(false)
	cfg.maxFeatures = 37
	b := newForestColumns(CSR{Cols: d, RowPtr: []int{0}}).builder(cfg, nil, 2)
	defer b.release()
	ref := cartBuilder{cfg: cfg, rng: &lcg{state: 17}}
	b.rng.state = 17
	for range 4 {
		if !slices.Equal(b.features(), ref.candidateFeatures(d)) {
			t.Fatal("feature order")
		}
	}
	x := CSR{Cols: d, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{4, 4, 4}, Values: []float64{math.Copysign(0, -1), 1, 2}}
	m := NewRandomForestClassifier(WithNumTrees(4))
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	y := []int{-1, -1, 4, 4}
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	m.trees = &forest{roots: []int{0}, nodes: forestTree{{value: .5, feature: 4, left: 1}, {value: 0}, {value: 1}}}
	pred, err := m.PredictCSR(x)
	if err != nil || !slices.Equal(pred, y) {
		t.Fatal(pred, err)
	}
	if _, err := m.PredictCSR(CSR{Cols: d, RowPtr: []int{0}}); err != nil {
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

func BenchmarkForestQueryCSR(b *testing.B) {
	for _, tc := range sparseForestCases {
		x, y, q, _ := tc.data()
		m := tc.model()
		if err := m.FitCSR(olsCSR(x), y); err != nil {
			b.Fatal(err)
		}
		query := olsCSR(q)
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

func TestForestSparseTileReuse(t *testing.T) {
	for _, d := range []int{101, 65, 521, 2049, 77} {
		x, y, q, _ := (sparseTreeCase{"signed", 311, d, 4, 5, 7, Gini}).data()
		m := NewRandomForestClassifier(WithNumTrees(18), WithSeed(47), WithForestMaxDepth(6))
		if err := m.FitCSR(olsCSR(x), y); err != nil {
			t.Fatal(err)
		}
		clear(q[35])
		for _, n := range []int{31, 32, 33, 127, 997} {
			want, err := m.Predict(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			got, err := m.PredictCSR(olsCSR(q[:n]))
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("d=%d n=%d: %v", d, n, err)
			}
		}
	}
}

// Repeated bootstrap draws count toward minimum leaf size even if
// only one distinct row represents a whole child.
func TestForestSparseWeightedCuts(t *testing.T) {
	x := gmmRows(64, 129)
	y := make([]int, len(x))
	for i, r := range x {
		y[i] = i % 3
		r[0] = float64(i%4) - 1
		r[128] = float64(i%3 + 1)
		for j := 1; j < 128; j++ {
			if (i+j)%7 == 0 {
				r[j] = float64(i%5) - 2
			}
		}
	}
	columns := newForestColumns(olsCSR(x))
	for _, criterion := range []Criterion{Gini, Entropy} {
		for _, features := range []int{12, 64, 128, 129} {
			cfg := defaultTreeConfig(false)
			cfg.maxFeatures, cfg.minSamplesLeaf, cfg.criterion = features, 5, criterion
			b := columns.builder(cfg, y, 3)
			for round := range 10 {
				sample := make([]int, len(x))
				for j := range sample {
					sample[j] = (round + min(j/5, 6)*7) % len(x)
				}
				seed := uint64(91 + round)
				rows, labels := new(gatherBuf).take(x, y, sample)
				ref := cartBuilder{x: rows, yi: labels, nClasses: 3, cfg: cfg, rng: &lcg{state: seed}}
				want := ref.buildForestTree(len(x), 129)
				got := b.build(sample, seed)
				if !slices.Equal(got, want) || ref.rng.state != b.rng.state {
					t.Fatalf("round %d criterion %v features %d: changed weighted split", round, criterion, features)
				}
			}
			b.release()
		}
	}
}

func TestForestSparsePostingBoundaries(t *testing.T) {
	// Cross both the small-node feature mask limit and the large-node
	// membership threshold. Keep the final column active in every row
	// to exercise a full posting after earlier candidates win.
	const n = 256
	for _, d := range []int{64, 65, 1024, 1025} {
		x, y := gmmRows(n, d), make([]int, n)
		for i, row := range x {
			y[i] = (i / 3) % 4
			row[i%11] = float64(i%7) - 3
			row[d-1] = float64(1 + i%3)
			row[12] = math.Copysign(0, -1)
			if i%5 == 1 {
				row[d-2] = float64(i%4 + 1)
			}
		}
		cols := newForestColumns(regTreeCSR(x))
		for _, criterion := range []Criterion{Gini, Entropy} {
			cfg := defaultTreeConfig(false)
			cfg.maxDepth, cfg.maxFeatures, cfg.criterion = 7, d, criterion
			b := cols.builder(cfg, y, 4)
			for _, unique := range []int{31, 32, 33, 5, 129} {
				idx := make([]int, n)
				for i := range idx {
					idx[i] = ((i%unique)*73 + 11) % n
				}
				seed := uint64(137 + unique)
				rows, labels := new(gatherBuf).take(x, y, idx)
				ref := cartBuilder{x: rows, yi: labels, nClasses: 4, cfg: cfg, rng: &lcg{state: seed}}
				want := ref.buildForestTree(n, d)
				got := b.build(idx, seed)
				if !slices.Equal(got, want) || ref.rng.state != b.rng.state {
					t.Fatalf("d=%d unique=%d criterion=%v changed weighted tree", d, unique, criterion)
				}
			}
			b.release()
		}
	}
}
