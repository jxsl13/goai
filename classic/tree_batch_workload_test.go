package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type cartBatchCase struct {
	name           string
	depth, queries int
}

var cartBatches = []cartBatchCase{
	{"leaf", 0, 1024}, {"stump", 1, 1024}, {"two", 2, 1024}, {"three", 3, 1024},
	{"four", 4, 1024}, {"six", 6, 1024}, {"eight", 8, 1024}, {"deep", -1, 1024},
	{"short", 3, 65}, {"tail", 6, 257}, {"large", 5, 8192}, {"largeDeep", 16, 8192},
	{"nine", 9, 1024}, {"twelve", 12, 1024}, {"fifteen", 15, 1024},
	{"tinyDeep", -1, 31}, {"blockDeep", -1, 128}, {"tailDeep", -1, 513},
	{"manyDeep", -1, 8192},
}

func (c cartBatchCase) models(t testing.TB) (*DecisionTreeClassifier, *DecisionTreeRegressor, [][]float64) {
	const n = 4096
	x, l, y := requestData(n+c.queries, 16, 5)
	a := NewDecisionTreeClassifier(WithMaxDepth(c.depth))
	b := NewDecisionTreeRegressor(WithMaxDepth(c.depth))
	if err := a.Fit(x[:n], l[:n]); err != nil {
		t.Fatal(err)
	}
	if err := b.Fit(x[:n], y[:n]); err != nil {
		t.Fatal(err)
	}
	// Both Go and the scikit-learn tree see the same coordinates.
	for _, row := range x[n:] {
		for j, v := range row {
			row[j] = float64(float32(v))
		}
	}
	return a, b, x[n:]
}

func BenchmarkTreeBatch(b *testing.B) {
	for _, c := range cartBatches {
		a, r, x := c.models(b)
		b.Run(c.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if _, err := a.Predict(x); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if _, err := r.Predict(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportTreeBatch(t *testing.T) {
	dir := os.Getenv("GOAI_CART_BATCH")
	if dir == "" {
		t.Skip("set GOAI_CART_BATCH to export")
	}
	for _, c := range cartBatches {
		a, r, x := c.models(t)
		labels, err := a.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		values, err := r.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(c.queries), int64(len(x[0])), int64(len(a.classes))})
		for _, row := range x {
			write(row)
		}
		for _, root := range []*cartNode{a.root, r.root} {
			nodes := compactTree(root, root == a.root)
			write(int64(len(nodes)))
			for _, node := range nodes {
				write(node.value)
				write(node.left)
				write(node.feature)
			}
		}
		for _, v := range labels {
			write(int64(v))
		}
		write(values)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
