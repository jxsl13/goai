package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type knnBatchCase struct {
	knnCase
	csr    bool
	unique int
}

var knnBatches = []knnBatchCase{
	{knnCase{"dense", 4096, 20, 5, 512, KNNEuclidean, 3}, false, 512},
	{knnCase{"plane", 8192, 2, 7, 512, KNNManhattan, 7}, false, 512},
	{knnCase{"classes", 4096, 2, 7, 256, KNNEuclidean, 4096}, false, 256},
	{knnCase{"repeat", 4096, 20, 5, 512, KNNEuclidean, 3}, false, 32},
	{knnCase{"local", 2048, 256, 5, 256, KNNEuclidean, 5}, true, 256},
	{knnCase{"taxi", 2048, 256, 7, 256, KNNManhattan, 5}, true, 256},
	{knnCase{"scatter", 2048, 512, 5, 1024, KNNEuclidean, 7}, true, 64},
	{knnCase{"repeatedL1", 2048, 256, 7, 1024, KNNManhattan, 5}, true, 32},
	{knnCase{"partial", 2048, 256, 7, 1024, KNNEuclidean, 5}, true, 512},
	{knnCase{"csrClasses", 4096, 256, 7, 256, KNNEuclidean, 4096}, true, 256},
}

func (tc knnBatchCase) inputs() ([][]float64, []int, [][]float64) {
	var x, q [][]float64
	var y []int
	if tc.csr {
		if tc.name == "scatter" {
			tc.name = "scattered"
		}
		x, y, q = tc.sparseData()
	} else {
		x, y, q = tc.data()
	}
	if tc.unique < len(q) {
		for i := tc.unique; i < len(q); i++ {
			copy(q[i], q[i%tc.unique])
		}
		rand.New(rand.NewPCG(45, 133)).Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
	}
	return x, y, q
}

func (tc knnBatchCase) models(t testing.TB, x [][]float64, y []int) (*KNNClassifier, *KNNRegressor) {
	t.Helper()
	opts := []KNNOption{WithKNNMetric(tc.metric), WithKNNK(tc.k)}
	m, r := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
	targets := make([]float64, len(y))
	for i, v := range y {
		targets[i] = float64(v)
	}
	var a, b error
	if tc.csr {
		train := olsCSR(x)
		a = m.FitCSR(train, y)
		b = r.FitCSR(train, targets)
	} else {
		a = m.Fit(x, y)
		b = r.Fit(x, targets)
	}
	if a != nil || b != nil {
		t.Fatalf("fit %v %v", a, b)
	}
	return m, r
}

func BenchmarkKNNBatch(b *testing.B) {
	for _, tc := range knnBatches {
		b.Run(tc.name, func(b *testing.B) {
			x, y, q := tc.inputs()
			m, r := tc.models(b, x, y)
			z := olsCSR(q)
			for _, op := range []string{"labels", "proba", "separate", "reg"} {
				b.Run(op, func(b *testing.B) {
					for b.Loop() {
						var err error
						if op == "reg" {
							if tc.csr {
								_, err = r.PredictCSR(z)
							} else {
								_, err = r.Predict(q)
							}
						} else {
							if op != "proba" {
								if tc.csr {
									_, err = m.PredictCSR(z)
								} else {
									_, err = m.Predict(q)
								}
								if err != nil {
									b.Fatal(err)
								}
							}
							if op != "labels" {
								if tc.csr {
									_, err = m.PredictProbaCSR(z)
								} else {
									_, err = m.PredictProba(q)
								}
							}
						}
						if err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		})
	}
}

func TestExportKNNBatch(t *testing.T) {
	dir := os.Getenv("GOAI_KNN_BATCH")
	if dir == "" {
		t.Skip("set GOAI_KNN_BATCH to export")
	}
	for _, tc := range knnBatches {
		t.Run(tc.name, func(t *testing.T) {
			x, y, q := tc.inputs()
			m, r := tc.models(t, x, y)
			var labels []int
			var probs [][]float64
			var reg []float64
			var a, b, c error
			if tc.csr {
				z := olsCSR(q)
				labels, a = m.PredictCSR(z)
				probs, b = m.PredictProbaCSR(z)
				reg, c = r.PredictCSR(z)
			} else {
				labels, a = m.Predict(q)
				probs, b = m.PredictProba(q)
				reg, c = r.Predict(q)
			}
			if a != nil || b != nil || c != nil {
				t.Fatalf("prediction %v %v %v", a, b, c)
			}
			f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			write := func(v any) {
				if err := binary.Write(f, binary.LittleEndian, v); err != nil {
					t.Fatal(err)
				}
			}
			csr := int64(0)
			if tc.csr {
				csr = 1
			}
			write([]int64{int64(tc.n), int64(tc.d), int64(tc.k), int64(tc.q), int64(tc.metric), int64(tc.classes), csr})
			for _, rows := range [][][]float64{x, q, probs} {
				for _, row := range rows {
					write(row)
				}
			}
			for _, values := range [][]int{y, labels} {
				for _, v := range values {
					write(int64(v))
				}
			}
			write(reg)
		})
	}
}
