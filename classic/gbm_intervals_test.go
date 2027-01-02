package classic

import (
	"math"
	"slices"
	"sync"
	"testing"
)

func TestGBMIntervalScores(t *testing.T) {
	// Both sides of the direct-index limit, duplicate cuts and exact
	// threshold hits. Most queries have a single effective feature.
	const d = 10000000
	var trees []*gbmTree
	for i, f := range []int{0, 2047, 2048, d - 1, 2048, 0, 2047, d - 1} {
		cut := []float64{-2, 0, 3, -.25, 3, 2, -1, .75}[i]
		trees = append(trees, &gbmTree{root: &gbmNode{feature: f, threshold: cut, left: &gbmNode{leaf: true, value: float64(i) - 4}, right: &gbmNode{leaf: true, value: float64(i) + 7}}})
	}
	for _, depth := range []int{3, 5} {
		packed := packGBM(trees, depth, d)
		plain := trees
		if packed != nil {
			plain = nil
		}
		b := new(boostProjection)
		if !b.prepare(plain, packed) || !b.intervals() {
			t.Fatal("missing interval table")
		}
		x := CSR{Cols: d, RowPtr: []int{0}}
		vals := []float64{math.Inf(-1), -2, -1, -.25, math.Copysign(0, -1), 0, .75, 2, 3, math.Inf(1)}
		for i := range 2053 {
			for j, f := range []int{0, 2047, 2048, d - 1} {
				if j != i%4 && i%17 != 1 {
					continue
				}
				v := vals[1+(i/4)%(len(vals)-2)]
				if i%3 != 0 {
					v = math.Nextafter(v, vals[(i%3-1)*(len(vals)-1)])
				}
				x.ColInd = append(x.ColInd, f)
				x.Values = append(x.Values, v)
			}
			x.RowPtr = append(x.RowPtr, len(x.Values))
		}
		if !b.sparseQueries(x) {
			t.Fatal("expected reusable sample")
		}
		got, err := boostScoresCSR(x, true, d, .37, .11, plain, packed)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float64, len(got))
		b.score(x, 0, len(got), want, .37, .11)
		if !slices.Equal(got, want) {
			t.Fatalf("depth %d changed score", depth)
		}
	}
}

func TestGBMIntervalLimits(t *testing.T) {
	b := new(boostProjection)
	many := make([]gbmShallow, 160)
	for i := range many {
		for j := range many[i].features {
			many[i].features[j] = j
			many[i].thresholds[j] = float64(i)
		}
	}
	if !b.prepare(nil, many) || b.intervals() {
		t.Fatal("accepted oversized interval table")
	}
	many[0].thresholds[0] = math.NaN()
	if !b.prepare(nil, many[:4]) || b.intervals() {
		t.Fatal("accepted unordered threshold")
	}
	if !b.prepare(nil, many[1:]) || b.intervals() {
		t.Fatal("unexpected interval limit")
	}
	if !b.prepare(nil, many[1:3]) || !b.intervals() {
		t.Fatal("stale interval state")
	}
	x := CSR{Cols: 64, RowPtr: []int{0}}
	for range 512 {
		x.ColInd = append(x.ColInd, 0, 1)
		x.Values = append(x.Values, 5, 8)
		x.RowPtr = append(x.RowPtr, len(x.Values))
	}
	if b.sparseQueries(x) {
		t.Fatal("accepted multi-feature sample")
	}
	row := make([]float64, b.width)
	if key, _ := b.key(csrRow{cols: []int{0, 1}, vals: []float64{.1, 1}}, row, false); key != 0 {
		t.Fatal("zero-equivalent features", key)
	}
	if key, _ := b.key(x.row(0), row, false); key != -1 {
		t.Fatal("multi-feature key", key)
	}
}

func TestGBMIntervalConcurrent(t *testing.T) {
	tc := sparseBoostCases[2]
	x, y, _, q, _, _ := tc.input()
	model := NewGradientBoostingRegressor(tc.opts(false)...)
	if err := model.FitCSR(regTreeCSR(x), y); err != nil {
		t.Fatal(err)
	}
	want, err := model.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	query := regTreeCSR(q)
	var wg sync.WaitGroup
	for worker := range 6 {
		wg.Go(func() {
			for round := range 4 {
				n := len(q) - worker*17 - round
				a := query
				a.RowPtr = a.RowPtr[:n+1]
				a.Values = a.Values[:a.RowPtr[n]]
				a.ColInd = a.ColInd[:len(a.Values)]
				got, err := model.PredictCSR(a)
				if err != nil || !slices.Equal(got, want[:n]) {
					t.Errorf("worker %d n=%d err=%v", worker, n, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestGBMIntervalCollisions(t *testing.T) {
	// 2048 distinct patterns in 1024 slots force collisions. Include
	// the highest decision bit and repeat patterns in reverse order.
	trees := make([]*gbmTree, 65)
	for i := range trees {
		trees[i] = &gbmTree{root: &gbmNode{feature: i, left: &gbmNode{leaf: true}, right: &gbmNode{leaf: true, value: math.Ldexp(1, i%12)}}}
	}
	x := CSR{Cols: 65, RowPtr: []int{0}}
	for i := range 4096 {
		pattern := min(i, 4095-i)
		for j := range 11 {
			if pattern&(1<<j) != 0 {
				x.ColInd = append(x.ColInd, j)
				x.Values = append(x.Values, 1)
			}
		}
		x.ColInd = append(x.ColInd, 63)
		x.Values = append(x.Values, 1)
		x.RowPtr = append(x.RowPtr, len(x.Values))
	}
	b := new(boostProjection)
	for _, n := range []int{64, 65} {
		if !b.prepare(trees[:n], nil) || !b.intervals() {
			t.Fatal("failed to index stumps")
		}
		row := make([]float64, n)
		if n == 64 {
			if _, code := b.key(x.row(0), row, true); code != uint64(1)<<63 {
				t.Fatalf("highest bit: %x", code)
			}
		}
		got, want := make([]float64, 4096), make([]float64, 4096)
		b.cached(x, 0, len(got), got, 0, 1)
		b.score(x, 0, len(want), want, 0, 1)
		if !slices.Equal(got, want) {
			t.Fatalf("%d thresholds: reused incorrect score", n)
		}
	}
}
