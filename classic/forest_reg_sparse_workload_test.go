package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type sparseRegForestCase struct {
	sparseRegCase
	trees, features int
}

var sparseRegForestCases = []sparseRegForestCase{
	{sparseRegCase{"narrow", 2048, 64, 4, 10}, 16, 0},
	{sparseRegCase{"topics", 2048, 256, 6, 12}, 12, 0},
	{sparseRegCase{"wide", 1024, 1024, 5, 12}, 8, 0},
	{sparseRegCase{"quantized", 2048, 256, 8, 12}, 12, 0},
	{sparseRegCase{"noisy", 2048, 192, 5, 14}, 12, 0},
	{sparseRegCase{"offset", 1024, 128, 5, 8}, 8, 0},
	{sparseRegCase{"all", 1024, 128, 6, 8}, 8, 128},
	{sparseRegCase{"control", 1024, 64, 0, 9}, 8, 0},
	{sparseRegCase{"allQuantized", 1024, 128, 6, 8}, 8, 128},
	{sparseRegCase{"allOffset", 1024, 128, 6, 8}, 8, 128},
	{sparseRegCase{"allWide", 1024, 512, 5, 8}, 12, 512},
}

func (tc sparseRegForestCase) data() ([][]float64, []float64, [][]float64, []float64) {
	switch tc.name {
	case "allQuantized":
		tc.name = "quantized"
	case "allOffset":
		tc.name = "offset"
	}
	return tc.sparseRegCase.data()
}

func (tc sparseRegForestCase) model() *RandomForestRegressor {
	return NewRandomForestRegressor(WithNumTrees(tc.trees), WithSeed(17), WithMaxFeatures(tc.features), WithForestMaxDepth(tc.depth))
}

func BenchmarkSparseRegForest(b *testing.B) {
	for _, tc := range sparseRegForestCases {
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

func exportSparseRegForest(t *testing.T, fit func(*RandomForestRegressor, [][]float64, []float64) error) {
	dir := os.Getenv("GOAI_REG_FOREST")
	if dir == "" {
		t.Skip("set GOAI_REG_FOREST to export")
	}
	for _, tc := range sparseRegForestCases {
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
		write([]int64{int64(tc.n), int64(tc.d), int64(len(q)), int64(tc.depth), int64(len(m.trees.nodes)), int64(tc.trees), int64(resolveMaxFeatures(tc.features, tc.d, true)), int64(m.trees.depth)})
		for _, data := range [][][]float64{x, q} {
			for _, r := range data {
				write(r)
			}
		}
		for _, a := range [][]float64{y, z, pred} {
			write(a)
		}
		for _, v := range m.trees.roots {
			write(int64(v))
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

func TestExportSparseRegForest(t *testing.T) { exportSparseRegForest(t, (*RandomForestRegressor).Fit) }
