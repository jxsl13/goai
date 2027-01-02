package classic

import (
	"math"
	"slices"
	"testing"
)

func TestForestCSRBlocks(t *testing.T) {
	// Peel one row off the left branch at each split. With all 64
	// rows active this leaves 63 pending singleton branches.
	const d = 4096
	nodes := make(forestTree, 127)
	for i := range 63 {
		p := max(0, 2*i-1)
		nodes[p] = forestNode{left: uint32(2*i + 1 - p), feature: uint32(d - 1 - i), value: .5}
		nodes[2*i+2] = forestNode{value: float64(i)}
	}
	nodes[125] = forestNode{value: 63}
	f := &forest{nodes: nodes, roots: []int{0, 0, 0, 0}}
	classes := make([]int, 64)
	for i := range classes {
		classes[i] = i - 30
	}
	for _, n := range []int{64, 65, 127, 128, 129} {
		rows := gmmRows(n, d)
		for i, row := range rows {
			if i%64 < 63 {
				row[d-1-i%64] = 1
			}
			row[0] = math.Copysign(0, -1)
		}
		a := regTreeCSR(rows)
		labels := make([]int, n)
		if !f.predictCSRBlocks(a, classes, labels, nil) {
			t.Fatal("missed block traversal")
		}
		for i, v := range labels {
			if v != classes[i%64] {
				t.Fatalf("n=%d row=%d got %d", n, i, v)
			}
		}
	}
}

func TestForestCSRBlockOrdering(t *testing.T) {
	for _, d := range []int{64, 129, 1024, 4096} {
		x := gmmRows(129, d)
		for i, row := range x {
			row[0] = math.Copysign(0, -1)
			row[d-1] = []float64{-2, -1, 0, 1}[i%4]
		}
		// A full row exercises the largest possible local offset.
		for i := range x[63] {
			x[63][i] = 1
		}
		f := &forest{}
		for _, v := range []float64{1e16, 1, -1e16, 2} {
			f.roots = append(f.roots, len(f.nodes))
			f.nodes = append(f.nodes, forestNode{left: 1, feature: uint32(d - 1), value: -1}, forestNode{value: v}, forestNode{value: -v})
		}
		m := &RandomForestRegressor{trees: f, nFeature: d}
		want, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.PredictCSR(regTreeCSR(x))
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("d=%d order or threshold mismatch: %v", d, err)
		}
	}
}
