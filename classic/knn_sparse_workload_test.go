package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

var sparseKNNWorkloads = []knnCase{
	{"local", 2048, 256, 5, 256, KNNEuclidean, 5},
	{"taxi", 2048, 256, 7, 256, KNNManhattan, 5},
	{"wide", 2048, 1024, 5, 256, KNNEuclidean, 5},
	{"wideL1", 2048, 1024, 7, 256, KNNManhattan, 5},
	{"many", 4096, 128, 9, 512, KNNEuclidean, 7},
	{"scattered", 2048, 512, 5, 256, KNNEuclidean, 7},
	{"popular", 2048, 512, 5, 256, KNNEuclidean, 5},
	{"smallNorm", 1536, 256, 5, 192, KNNEuclidean, 5},
	{"neighbors", 1024, 257, 32, 128, KNNManhattan, 7},
}

func (tc knnCase) sparseData() ([][]float64, []int, [][]float64) {
	x := (densityWorkload{name: tc.name, n: tc.n + tc.q, d: tc.d}).sparseData()
	y := make([]int, tc.n)
	for i := range y {
		y[i] = i % tc.classes
	}
	return x[:tc.n], y, x[tc.n:]
}

func BenchmarkSparseNeighbors(b *testing.B) {
	for _, tc := range sparseKNNWorkloads {
		x, y, q := tc.sparseData()
		m := NewKNNClassifier(WithKNNMetric(tc.metric), WithKNNK(tc.k))
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSparseNeighbors(t *testing.T) {
	exportSparseNeighbors(t, func(m *KNNClassifier, x [][]float64, y []int, q [][]float64) ([]int, error) {
		if err := m.Fit(x, y); err != nil {
			return nil, err
		}
		return m.Predict(q)
	})
}

func exportSparseNeighbors(t *testing.T, run func(*KNNClassifier, [][]float64, []int, [][]float64) ([]int, error)) {
	dir := os.Getenv("GOAI_KNN_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_KNN_SPARSE to export")
	}
	for _, tc := range sparseKNNWorkloads {
		x, y, q := tc.sparseData()
		m := NewKNNClassifier(WithKNNMetric(tc.metric), WithKNNK(tc.k))
		pred, err := run(m, x, y, q)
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
		write([]int64{int64(tc.n), int64(tc.d), int64(tc.k), int64(tc.q), int64(tc.metric)})
		for _, matrix := range [][][]float64{x, q} {
			for _, r := range matrix {
				write(r)
			}
		}
		for _, ids := range [][]int{y, pred} {
			for _, v := range ids {
				write(int64(v))
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
