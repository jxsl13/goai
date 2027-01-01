package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type sparseBoostCase struct {
	sparseRegCase
	rounds   int
	fraction float64
	binary   bool
}

var sparseBoostCases = []sparseBoostCase{
	{sparseRegCase{"narrow", 4096, 64, 4, 3}, 12, 1, false},
	{sparseRegCase{"topics", 4096, 256, 6, 3}, 12, 1, false},
	{sparseRegCase{"wide", 2048, 1024, 5, 3}, 12, 1, false},
	{sparseRegCase{"quantized", 2048, 256, 8, 4}, 12, 1, false},
	{sparseRegCase{"sample", 2048, 192, 5, 3}, 12, .65, false},
	{sparseRegCase{"flags", 2048, 256, 6, 3}, 12, 1, true},
	{sparseRegCase{"control", 1024, 64, 0, 3}, 12, 1, false},
}

func (tc sparseBoostCase) input() ([][]float64, []float64, []int, [][]float64, []float64, []int) {
	x, y, q, z := tc.data()
	labels := func(rows [][]float64, v []float64) []int {
		out := make([]int, len(v))
		for i, r := range rows {
			if tc.binary {
				for j, a := range r {
					if a != 0 {
						r[j] = 1
					}
				}
				v[i] = 3*r[0] - 2*r[1] + .5*r[2] - .25
			}
			if v[i] > 0 {
				out[i] = 1
			}
		}
		return out
	}
	return x, y, labels(x, y), q, z, labels(q, z)
}

func (tc sparseBoostCase) opts(histogram bool) []GBMOption {
	opts := []GBMOption{WithGBMNEstimators(tc.rounds), WithGBMMaxDepth(tc.depth), WithGBMSubsample(tc.fraction), WithGBMSeed(17), WithGBMNewtonLeaves()}
	if histogram {
		opts = append(opts, WithGBMHistogram(255))
	}
	return opts
}

func BenchmarkSparseBoost(b *testing.B)     { benchmarkSparseBoost(b, false) }
func BenchmarkSparseHistogram(b *testing.B) { benchmarkSparseBoost(b, true) }

func benchmarkSparseBoost(b *testing.B, histogram bool) {
	for _, tc := range sparseBoostCases {
		x, y, l, _, _, _ := tc.input()
		opts := tc.opts(histogram)
		b.Run(tc.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingRegressor(opts...).Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingClassifier(opts...).Fit(x, l); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSparseBoost(t *testing.T)     { exportSparseBoost(t, false) }
func TestExportSparseHistogram(t *testing.T) { exportSparseBoost(t, true) }

func exportSparseBoost(t *testing.T, histogram bool) {
	dir := os.Getenv("GOAI_BOOST_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_BOOST_SPARSE to export")
	}
	for _, tc := range sparseBoostCases {
		x, y, l, q, z, truth := tc.input()
		reg := NewGradientBoostingRegressor(tc.opts(histogram)...)
		cls := NewGradientBoostingClassifier(tc.opts(histogram)...)
		if err := reg.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := cls.Fit(x, l); err != nil {
			t.Fatal(err)
		}
		pred, err := reg.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		proba, err := cls.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		writeBoostExport(t, dir, tc, x, q, y, z, l, truth, pred, proba, reg, cls)
	}
}

func writeBoostExport(t *testing.T, dir string, tc sparseBoostCase, x, q [][]float64, y, z []float64, l, truth []int, pred, proba []float64, reg *GradientBoostingRegressor, cls *GradientBoostingClassifier) {
	f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
	if err != nil {
		t.Fatal(err)
	}
	write := func(v any) {
		if err := binary.Write(f, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	write([]int64{int64(tc.n), int64(tc.d), int64(len(q)), int64(tc.depth), int64(tc.rounds)})
	write(tc.fraction)
	for _, data := range [][][]float64{x, q} {
		for _, r := range data {
			write(r)
		}
	}
	write(y)
	write(z)
	for _, labels := range [][]int{l, truth} {
		for _, v := range labels {
			write(int64(v))
		}
	}
	write(pred)
	write(proba)
	write(reg.trainLoss)
	write(cls.trainLoss)
	var visit func(*gbmNode)
	visit = func(node *gbmNode) {
		write(int64(node.feature))
		write(node.value)
		write(node.threshold)
		write(node.leaf)
		if !node.leaf {
			visit(node.left)
			visit(node.right)
		}
	}
	for _, model := range [][]*gbmTree{reg.trees, cls.trees} {
		for _, tree := range model {
			visit(tree.root)
		}
	}
	for _, model := range [][]gbmShallow{reg.packed, cls.packed} {
		for _, tree := range model {
			for _, v := range tree.features {
				write(int64(v))
			}
			write(tree.thresholds)
			write(tree.leaves)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}
