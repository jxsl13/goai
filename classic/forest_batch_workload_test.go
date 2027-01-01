package classic

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

type forestBatchCase struct {
	name                  string
	trees, depth, classes int
}

var forestBatchCases = []forestBatchCase{
	{"three", 67, 3, 5},
	{"six", 97, 6, 2},
	{"stumps", 100, 1, 2},
	{"two", 100, 2, 2},
	{"shallow", 100, 4, 2},
	{"mixed", 48, 8, 2},
	{"deep", 100, -1, 2},
	{"many", 100, 8, 17},
	{"few", 10, 8, 4},
	{"tail", 137, 5, 7},
}

func (c forestBatchCase) models(t testing.TB) (*RandomForestClassifier, *RandomForestRegressor, [][]float64, []int, []float64) {
	const n = 1024
	x, l, y := requestData(n+1024, 16, c.classes)
	opts := []ForestOption{WithNumTrees(c.trees), WithForestMaxDepth(c.depth), WithSeed(17)}
	a, b := NewRandomForestClassifier(opts...), NewRandomForestRegressor(opts...)
	if err := a.Fit(x[:n], l[:n]); err != nil {
		t.Fatal(err)
	}
	if err := b.Fit(x[:n], y[:n]); err != nil {
		t.Fatal(err)
	}
	return a, b, x, l, y
}

func BenchmarkForestBatch(b *testing.B) {
	for _, c := range forestBatchCases {
		a, r, x, _, _ := c.models(b)
		q := x[1024:]
		b.Run(c.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if _, err := a.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if _, err := r.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportForestBatch(t *testing.T) {
	dir := os.Getenv("GOAI_FOREST_BATCH")
	if dir == "" {
		t.Skip("set GOAI_FOREST_BATCH for comparisons")
	}
	for _, c := range forestBatchCases {
		a, r, x, l, y := c.models(t)
		t.Logf("%s classifier %d nodes, regressor %d nodes", c.name, len(a.trees.nodes), len(r.trees.nodes))
		cls, err := a.Predict(x[1024:])
		if err != nil {
			t.Fatal(err)
		}
		reg, err := r.Predict(x[1024:])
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
		write([]int64{int64(c.trees), int64(c.depth), int64(c.classes)})
		for _, row := range x {
			write(row)
		}
		for _, labels := range [][]int{l, cls} {
			for _, v := range labels {
				write(int64(v))
			}
		}
		write(y)
		write(reg)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkForestLatency(b *testing.B) {
	for _, c := range forestBatchCases {
		if c.depth < 1 || c.depth > 6 {
			continue
		}
		a, r, x, _, _ := c.models(b)
		q := x[1024:]
		for _, n := range []int{1, 3, 16} {
			b.Run(fmt.Sprintf("%s/cls%d", c.name, n), func(b *testing.B) {
				for b.Loop() {
					if _, err := a.Predict(q[:n]); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(fmt.Sprintf("%s/reg%d", c.name, n), func(b *testing.B) {
				for b.Loop() {
					if _, err := r.Predict(q[:n]); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
