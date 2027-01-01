package classic

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type knnCase struct {
	name       string
	n, d, k, q int
	metric     KNNMetric
	classes    int
}

var knnWorkloads = []knnCase{
	{"tiny", 16, 4, 5, 512, KNNEuclidean, 3},
	{"line", 16384, 1, 5, 1024, KNNEuclidean, 3},
	{"plane", 16384, 2, 5, 1024, KNNEuclidean, 3},
	{"space", 8192, 3, 7, 512, KNNManhattan, 3},
	{"low", 4096, 4, 5, 512, KNNEuclidean, 3},
	{"lineL1", 16384, 1, 7, 1024, KNNManhattan, 3},
	{"planeL1", 16384, 2, 7, 1024, KNNManhattan, 3},
	{"spaceL2", 8192, 3, 7, 512, KNNEuclidean, 3},
	{"fourL1", 4096, 4, 5, 512, KNNManhattan, 3},
	{"five", 4096, 5, 5, 512, KNNEuclidean, 3},
	{"fiveL1", 4096, 5, 5, 512, KNNManhattan, 3},
	{"local", 257, 3, 3, 128, KNNEuclidean, 3},
	{"neighbors", 8192, 3, 32, 512, KNNManhattan, 7},
	{"medium", 4096, 8, 5, 512, KNNEuclidean, 3},
	{"mediumL1", 4096, 8, 5, 512, KNNManhattan, 3},
	{"dense", 4096, 20, 5, 512, KNNEuclidean, 3},
	{"denseL1", 4096, 20, 5, 512, KNNManhattan, 3},
	{"wide", 4096, 64, 5, 512, KNNEuclidean, 3},
	{"pair", 2049, 32, 2, 512, KNNEuclidean, 3},
	{"tail", 4093, 63, 7, 512, KNNEuclidean, 3},
	{"one", 4096, 64, 1, 512, KNNEuclidean, 3},
	{"sixteen", 4096, 64, 16, 512, KNNEuclidean, 7},
	{"larger", 8192, 64, 5, 256, KNNEuclidean, 3},
	{"long", 16389, 32, 5, 256, KNNEuclidean, 3},
	{"widest", 4096, 128, 5, 512, KNNEuclidean, 3},
	{"edge", 1027, 129, 7, 128, KNNEuclidean, 3},
	{"features", 2048, 256, 5, 256, KNNEuclidean, 3},
	{"image", 2048, 784, 5, 128, KNNEuclidean, 10},
	{"big", 1024, 1024, 5, 96, KNNEuclidean, 3},
	{"clusters", 2048, 128, 5, 128, KNNEuclidean, 3},
	{"offsets", 2048, 128, 5, 128, KNNEuclidean, 3},
	{"outlier", 2048, 129, 5, 128, KNNEuclidean, 3},
	{"islands", 4099, 63, 7, 256, KNNEuclidean, 5},
	{"borders", 2049, 64, 5, 128, KNNEuclidean, 3},
	{"uneven", 3075, 128, 5, 256, KNNEuclidean, 7},
	{"separated", 2048, 128, 5, 128, KNNEuclidean, 3},
	{"wideL1", 4096, 64, 5, 512, KNNManhattan, 3},
	{"largeK", 4096, 8, 1024, 64, KNNEuclidean, 3},
	{"manyClasses", 8192, 2, 7, 512, KNNEuclidean, 8192},
}

var knnLines = []knnCase{
	{"one", 16384, 1, 1, 1024, KNNEuclidean, 3},
	{"line", 16384, 1, 5, 1024, KNNEuclidean, 3},
	{"lineL1", 16384, 1, 7, 1024, KNNManhattan, 3},
	{"ordered", 16384, 1, 17, 1024, KNNEuclidean, 3},
	{"ties", 16384, 1, 7, 1024, KNNEuclidean, 3},
	{"sixty", 16384, 1, 64, 1024, KNNManhattan, 3},
	{"hundred", 16384, 1, 101, 512, KNNEuclidean, 3},
	{"wideVote", 4096, 1, 513, 128, KNNManhattan, 5},
	{"small", 127, 1, 7, 512, KNNEuclidean, 3},
}

func (tc knnCase) data() ([][]float64, []int, [][]float64) {
	x, y := knnGeometryData(tc.n+tc.q, tc.d, "uniform")
	switch tc.name {
	case "ordered":
		slices.SortFunc(x[:tc.n], func(a, b []float64) int { return cmp.Compare(a[0], b[0]) })
	case "ties":
		// All rows at one coordinate have the same class. Backend-specific
		// ordering among duplicates therefore cannot change the vote.
		for i := range tc.n {
			x[i][0] = float64(i%48) / 48
		}
	case "clusters":
		x, y = knnGeometryData(tc.n+tc.q, tc.d, "blobs")
	case "offsets":
		for _, row := range x {
			for j := range row {
				row[j] += float64(j % 8)
			}
		}
	case "outlier":
		x[tc.n-1][tc.d-1] = 4
	case "islands":
		for i, row := range x {
			for j := range row {
				row[j] = row[j]*.02 + float64((i%5)*(1+j%2))*.2
			}
		}
	case "borders":
		for i, row := range x {
			shift := float64(i % 2)
			if i >= tc.n {
				shift = .5
			}
			for j := range row {
				row[j] = row[j]*.04 + shift
			}
		}
	case "uneven":
		for i, row := range x {
			shift := 0.
			if i%7 == 0 {
				shift = .85
			}
			for j := range row {
				row[j] = row[j]*.05 + shift
			}
		}
	case "separated":
		for i, row := range x {
			for j := range row {
				row[j] = row[j]*.03 + float64(i%3)*.45
			}
		}
	}
	for i := range tc.n {
		y[i] = i % tc.classes
	}
	return x[:tc.n], y[:tc.n], x[tc.n:]
}
func BenchmarkKNNWorkload(b *testing.B) { benchmarkKNNCases(b, knnWorkloads) }
func BenchmarkKNNLine(b *testing.B)     { benchmarkKNNCases(b, knnLines) }
func benchmarkKNNCases(b *testing.B, cases []knnCase) {
	for _, tc := range cases {
		x, y, q := tc.data()
		m := NewKNNClassifier(WithKNNMetric(tc.metric), WithKNNK(tc.k))
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name, func(b *testing.B) {
			b.Run("Fit", func(b *testing.B) {
				for b.Loop() {
					if err := m.Fit(x, y); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("Predict", func(b *testing.B) {
				for b.Loop() {
					if _, err := m.Predict(q); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

func BenchmarkKNNOutputs(b *testing.B) {
	x, y, q := knnWorkloads[0].data()
	m := NewKNNClassifier(WithKNNWeights(KNNDistance))
	if err := m.Fit(x, y); err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{1, 32, 512} {
		b.Run(fmt.Sprintf("n%d", n), func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProba(q[:n]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestExportKNNWorkloads supplies identical inputs to bench_knn_workloads.py.
func TestExportKNNWorkloads(t *testing.T) { exportKNNCases(t, knnWorkloads) }
func TestExportKNNLines(t *testing.T)     { exportKNNCases(t, knnLines) }
func exportKNNCases(t *testing.T, cases []knnCase) {
	dir := os.Getenv("GOAI_KNN_WORKLOAD_DIR")
	if dir == "" {
		t.Skip("set GOAI_KNN_WORKLOAD_DIR to export")
	}
	for _, tc := range cases {
		x, y, q := tc.data()
		m := NewKNNClassifier(WithKNNMetric(tc.metric), WithKNNK(tc.k))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		p := 2
		if tc.metric == KNNManhattan {
			p = 1
		}
		prefix := filepath.Join(dir, fmt.Sprintf("%s-%d-%d", tc.name, tc.k, p))
		perfWriteCSV(t, prefix+"-x.csv", append(x, q...), nil)
		perfWriteCSV(t, prefix+"-y.csv", nil, y)
		perfWriteCSV(t, prefix+"-pred.csv", nil, pred)
	}
}
