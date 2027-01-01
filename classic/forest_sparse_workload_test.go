package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type sparseForestCase struct {
	sparseTreeCase
	trees, features int
}

var sparseForestCases = []sparseForestCase{
	{sparseTreeCase{"topics", 4096, 256, 8, 6, 12, Gini}, 32, 0},
	{sparseTreeCase{"wide", 2048, 1024, 5, 5, 12, Gini}, 24, 0},
	{sparseTreeCase{"signed", 2048, 128, 3, 7, 9, Gini}, 24, 0},
	{sparseTreeCase{"entropy", 2048, 256, 8, 5, 10, Entropy}, 24, 0},
	{sparseTreeCase{"quantized", 4096, 256, 4, 8, 12, Gini}, 32, 0},
	{sparseTreeCase{"noisy", 2048, 192, 3, 5, 14, Gini}, 24, 0},
	{sparseTreeCase{"all", 1024, 128, 5, 6, 8, Gini}, 8, 128},
	{sparseTreeCase{"control", 1024, 64, 3, 0, 9, Gini}, 16, 0},
}

func (tc sparseForestCase) model() *RandomForestClassifier {
	return NewRandomForestClassifier(WithNumTrees(tc.trees), WithSeed(17), WithMaxFeatures(tc.features), WithForestMaxDepth(tc.depth), WithForestCriterion(tc.criterion))
}

func BenchmarkSparseForest(b *testing.B) {
	for _, tc := range sparseForestCases {
		x, y, _, _ := tc.data()
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func exportSparseForest(t *testing.T, fit func(*RandomForestClassifier, [][]float64, []int) error) {
	dir := os.Getenv("GOAI_FOREST_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_FOREST_SPARSE to export")
	}
	for _, tc := range sparseForestCases {
		x, y, q, z := tc.data()
		m := tc.model()
		if err := fit(m, x, y); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(tc.n), int64(tc.d), int64(len(q)), int64(tc.depth), int64(tc.criterion), int64(len(m.trees.nodes)), int64(tc.trees), int64(resolveMaxFeatures(tc.features, tc.d, false)), int64(m.trees.depth)})
		for _, data := range [][][]float64{x, q} {
			for _, r := range data {
				write(r)
			}
		}
		for _, a := range [][]int{y, z, pred, m.trees.roots} {
			for _, v := range a {
				write(int64(v))
			}
		}
		for _, node := range m.trees.nodes {
			write(node.value)
			write(node.left)
			write(node.feature)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestExportSparseForest(t *testing.T) { exportSparseForest(t, (*RandomForestClassifier).Fit) }
