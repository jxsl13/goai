package classic

import (
	"math"
	"slices"
	"testing"
)

func TestGBMProjectionFallback(t *testing.T) {
	var b boostProjection
	var ids []int
	for i := 0; len(ids) < 13; i++ {
		if uint64(i)*0x9e3779b97f4a7c15>>55 == 0 {
			ids = append(ids, i)
		}
	}
	for i, f := range ids[:12] {
		if b.lookup(f, true) != i {
			t.Fatal("collision displaced a feature")
		}
	}
	if b.lookup(ids[12], true) != -1 {
		t.Fatal("accepted excessive probe chain")
	}
	packed := make([]gbmShallow, 45)
	for i := range packed {
		for j := range packed[i].features {
			packed[i].features[j] = i*7 + j
		}
	}
	if b.prepare(nil, packed) {
		t.Fatal("accepted too many features")
	}
	node := &gbmNode{leaf: true, value: 1}
	for range 512 {
		node = &gbmNode{left: node, right: &gbmNode{leaf: true}}
	}
	if b.prepare([]*gbmTree{{root: node}}, nil) {
		t.Fatal("accepted oversized tree")
	}
	for _, size := range []int{0, 8, 12, 13} {
		trees := make([]*gbmTree, max(4, size))
		for i := range trees {
			root := &gbmNode{leaf: true, value: float64(i)}
			if size != 0 {
				root = &gbmNode{feature: ids[i], threshold: -.25, left: root, right: &gbmNode{leaf: true, value: -float64(i)}}
			}
			trees[i] = &gbmTree{root: root}
		}
		for _, depth := range []int{3, 5} {
			// A fresh table on every call must forget prior collisions.
			packed := packGBM(trees, depth, 10000000)
			plain := trees
			if packed != nil {
				plain = nil
			}
			query := CSR{Cols: 10000000, RowPtr: []int{0}}
			for i := range 137 {
				if i%3 != 0 {
					query.ColInd = append(query.ColInd, ids[i%len(ids)])
					query.Values = append(query.Values, -1)
				}
				query.RowPtr = append(query.RowPtr, len(query.Values))
			}
			got, err := boostScoresCSR(query, true, query.Cols, .25, .125, plain, packed)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				want := .25
				for _, tree := range trees {
					want += .125 * tree.root.predictCSR(query.row(i))
				}
				if v != want {
					t.Fatalf("size=%d depth=%d row=%d got %g want %g", size, depth, i, v, want)
				}
			}
		}
	}
}

func TestGBMProjectionWidth(t *testing.T) {
	tc := sparseBoostCases[2]
	x, y, l, q, _, _ := tc.input()
	for _, depth := range []int{3, 5} {
		tc.depth = depth
		reg, cls := NewGradientBoostingRegressor(tc.opts(false)...), NewGradientBoostingClassifier(tc.opts(false)...)
		if err := reg.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := cls.Fit(x, l); err != nil {
			t.Fatal(err)
		}
		q[0][0] = math.Copysign(0, -1)
		pred, _ := reg.Predict(q)
		prob, _ := cls.PredictProba(q)
		for _, width := range []int{2049, 16384, 10000000} {
			train, query := spreadBoost(regTreeCSR(x), width), spreadBoost(regTreeCSR(q), width)
			if err := reg.FitCSR(train, y); err != nil {
				t.Fatal(err)
			}
			if err := cls.FitCSR(train, l); err != nil {
				t.Fatal(err)
			}
			got, err := reg.PredictCSR(query)
			if err != nil || !slices.Equal(got, pred) {
				t.Fatalf("width=%d depth=%d regression: %v", width, depth, err)
			}
			got, err = cls.PredictProbaCSR(query)
			if err != nil || !slices.Equal(got, prob) {
				t.Fatalf("width=%d depth=%d probability: %v", width, depth, err)
			}
		}
	}
}
