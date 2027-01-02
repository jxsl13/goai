package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestKNNCSRRanks(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 746))
	var s knnScratch
	for _, d := range []int{1, 17, 257, 4097} {
		for _, scale := range []float64{math.SmallestNonzeroFloat64, 0x1p-532, 1, 1e152, 1e159} {
			x := gmmRows(107, d)
			for i, row := range x {
				if i%7 == 0 {
					continue
				}
				for range 4 {
					row[rng.IntN(d)] = scale * float64(rng.IntN(11)-5)
				}
			}
			train := olsCSR(x[:97])
			qs := olsCSR(x[97:])
			for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
				for _, k := range []int{1, 5, 32, 97} {
					cfg := knnConfig{k: k, metric: metric}
					p := newCSRNeighbors(train, cfg).sparse
					s.generation = math.MaxUint32 - 2
					for i, q := range x[97:] {
						got := p.nearest(qs.row(i), &s)
						want := nearest(x[:97], q, cfg)
						if !slices.Equal(got, want) {
							t.Fatalf("d=%d scale=%g metric=%v k=%d row=%d", d, scale, metric, k, i)
						}
					}
				}
			}
		}
	}
}

func TestKNNCSRFormats(t *testing.T) {
	for _, d := range []int{7, 128} {
		x, y := knnGeometryData(373, d, "uniform")
		targets := make([]float64, 300)
		for i, row := range x {
			for j := range row {
				if (i+j)%23 != 0 {
					row[j] = 0
				}
			}
			if i < len(targets) {
				targets[i] = float64(i%13) - 5.25
			}
		}
		for _, weights := range []KNNWeights{KNNUniform, KNNDistance} {
			for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
				opts := []KNNOption{WithKNNK(7), WithKNNWeights(weights), WithKNNMetric(metric)}
				for _, csr := range []bool{false, true} {
					a, r := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
					if csr {
						train := olsCSR(x[:300])
						if err := a.FitCSR(train, y[:300]); err != nil {
							t.Fatal(err)
						}
						if err := r.FitCSR(train, targets); err != nil {
							t.Fatal(err)
						}
						clear(train.Values)
						clear(train.ColInd)
						clear(train.RowPtr)
					} else {
						if err := a.Fit(x[:300], y[:300]); err != nil {
							t.Fatal(err)
						}
						if err := r.Fit(x[:300], targets); err != nil {
							t.Fatal(err)
						}
					}
					q := x[300:]
					test := olsCSR(q)
					ids, err := a.PredictCSR(test)
					if err != nil {
						t.Fatal(err)
					}
					probs, err := a.PredictProbaCSR(test)
					if err != nil {
						t.Fatal(err)
					}
					pred, err := r.PredictCSR(test)
					if err != nil {
						t.Fatal(err)
					}
					dense, err := a.Predict(q)
					if err != nil || !slices.Equal(ids, dense) {
						t.Fatal("class mismatch", err)
					}
					values, err := r.Predict(q)
					if err != nil || !slices.Equal(pred, values) {
						t.Fatal("regression mismatch", err)
					}
					for i, row := range q {
						want := nearest(x[:300], row, a.cfg)
						scratch := new(knnScratch)
						shares := make([]float64, len(a.classes))
						a.probability(shares, want, scratch, false)
						if ids[i] != a.vote(want, scratch) || pred[i] != r.average(want, scratch) || !slices.Equal(probs[i], shares) || cap(probs[i]) != len(shares) {
							t.Fatalf("d=%d csr=%v metric=%v weights=%v row=%d", d, csr, metric, weights, i)
						}
					}
				}
			}
		}
	}
}

func TestKNNCSRValidation(t *testing.T) {
	m := NewKNNClassifier(WithKNNK(1))
	x := CSR{Cols: 3, RowPtr: []int{0, 1}, ColInd: []int{1}, Values: []float64{2}}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, []int{9}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Predict([][]float64{{0, math.NaN(), 0}}); err == nil {
		t.Fatal("accepted NaN")
	}
	x.ColInd[0] = 3
	if err := m.FitCSR(x, []int{8}); err == nil {
		t.Fatal("accepted out-of-range feature")
	}
	if _, err := m.PredictProbaCSR(x); err == nil {
		t.Fatal("accepted malformed query")
	}
	if got, err := m.PredictCSR(CSR{Cols: 3, RowPtr: []int{0, 0}}); err != nil || !slices.Equal(got, []int{9}) {
		t.Fatal(got, err)
	}
}

func BenchmarkCSRNeighbors(b *testing.B) {
	for _, tc := range sparseKNNWorkloads {
		x, y, q := tc.sparseData()
		train, query := olsCSR(x), olsCSR(q)
		m := NewKNNClassifier(WithKNNMetric(tc.metric), WithKNNK(tc.k))
		if err := m.FitCSR(train, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRNeighbors(t *testing.T) {
	exportSparseNeighbors(t, func(m *KNNClassifier, x [][]float64, y []int, q [][]float64) ([]int, error) {
		if err := m.FitCSR(olsCSR(x), y); err != nil {
			return nil, err
		}
		return m.PredictCSR(olsCSR(q))
	})
}
