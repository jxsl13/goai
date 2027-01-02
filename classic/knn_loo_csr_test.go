package classic

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func ExampleKNNClassifier_LeaveOneOutCSR() {
	x := CSR{Cols: 10000, RowPtr: []int{0, 1, 2, 3, 4}, ColInd: []int{1, 1, 90, 90}, Values: []float64{1, 1, 1, 1}}
	labels, err := NewKNNClassifier(WithKNNK(1)).LeaveOneOutCSR(x, []int{7, 8, 2, 2})
	fmt.Println(labels, err)
	// Output: [8 7 2 2] <nil>
}

func TestKNNBinaryPostings(t *testing.T) {
	rng := rand.New(rand.NewPCG(73, 98))
	var s knnScratch
	for _, d := range []int{1, 7, 128, 8193} {
		x := gmmRows(99, d)
		for i, row := range x {
			for range i % 9 {
				row[rng.IntN(d)] = 1
			}
		}
		if d > 1024 {
			// A folded posting can list a row twice for one query column.
			x[0][0], x[0][4096], x[1][4096] = 1, 1, 1
		}
		a := olsCSR(x)
		for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
			for _, k := range []int{1, 5, 49, len(x)} {
				cfg := knnConfig{k: k, metric: metric}
				index := newCSRNeighbors(a, cfg).sparse
				s.generation = math.MaxUint32 - 2
				for i := range 16 {
					q := a.row(i)
					if got, want := index.nearest(q, &s), nearest(x, x[i], cfg); !slices.Equal(got, want) {
						t.Fatalf("d=%d metric=%d k=%d i=%d got %v want %v", d, metric, k, i, got, want)
					}
				}
				continuous := slices.Clone(x[1])
				continuous[d-1] = .5
				if !slices.Equal(index.dense(continuous, &s), nearest(x, continuous, cfg)) {
					t.Fatal("continuous fallback")
				}
			}
		}
	}
}

func TestKNNLeaveOneOutCSR(t *testing.T) {
	for _, x := range [][][]float64{
		{{0, 0}, {1, 0}, {0, 1}, {0, 0}, {1, 1}, {1, 1}, {1, 0}},
		{{.25, 0}, {-1, 0}, {0, .5}, {0, 0}, {0, 1}, {.25, 0}, {0, -1}},
		{{math.MaxFloat64, 0}, {0, 0}, {0, 1}, {-1, 0}, {0, 2}, {0, 0}, {2, 2}},
	} {
		a := olsCSR(x)
		y := []int{-5, 1, 0, 1, 2, 4, 0}
		z := []float64{2, 3, 4, 1, 2, 4, 3}
		for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
			for _, weights := range []KNNWeights{KNNUniform, KNNDistance} {
				for _, k := range []int{1, 3, 6} {
					opts := []KNNOption{WithKNNK(k), WithKNNWeights(weights), WithKNNMetric(metric)}
					cls, reg := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
					labels, err := cls.LeaveOneOutCSR(a, y)
					if err != nil {
						t.Fatal(err)
					}
					values, err := reg.LeaveOneOutCSR(a, z)
					if err != nil {
						t.Fatal(err)
					}
					for i := range x {
						train := without(x, i)
						if err := cls.Fit(train, without(y, i)); err != nil {
							t.Fatal(err)
						}
						if err := reg.Fit(train, without(z, i)); err != nil {
							t.Fatal(err)
						}
						l, err := cls.Predict(x[i : i+1])
						if err != nil {
							t.Fatal(err)
						}
						v, err := reg.Predict(x[i : i+1])
						if err != nil {
							t.Fatal(err)
						}
						if l[0] != labels[i] || !(v[0] == values[i] || math.IsNaN(v[0]) && math.IsNaN(values[i]) || math.Abs(v[0]-values[i]) < 1e-14) {
							t.Fatalf("k=%d i=%d got %d,%g want %d,%g", k, i, labels[i], values[i], l[0], v[0])
						}
					}
				}
			}
		}
	}
}

func TestKNNLeaveOneOutCSRValidation(t *testing.T) {
	a := CSR{Cols: 1 << 28, RowPtr: []int{0, 1, 2, 2}, ColInd: []int{2, 2}, Values: []float64{1, 0}}
	m := NewKNNClassifier(WithKNNK(1))
	y := []int{8, 5, 6}
	if err := m.FitCSR(a, y); err != nil {
		t.Fatal(err)
	}
	before, _ := m.PredictCSR(a)
	labels, err := m.LeaveOneOutCSR(a, y)
	if err != nil || !slices.Equal(labels, []int{5, 6, 5}) {
		t.Fatalf("explicit zeros: %v %v", labels, err)
	}
	after, _ := m.PredictCSR(a)
	if !slices.Equal(before, after) {
		t.Fatal("model modified")
	}
	if _, err := m.LeaveOneOutCSR(a, y[:2]); err == nil {
		t.Fatal("wrong label length")
	}
	if _, err := NewKNNRegressor(WithKNNK(3)).LeaveOneOutCSR(a, []float64{0, 1, 2}); err == nil {
		t.Fatal("invalid k")
	}
	a.Values[1] = math.NaN()
	if _, err := m.LeaveOneOutCSR(a, y); err == nil {
		t.Fatal("nonfinite entry")
	}
	x := gmmRows(256, 257)
	x[123][42] = math.Inf(1)
	if _, err := m.LeaveOneOut(x, make([]int, 256)); err == nil {
		t.Fatal("nonfinite dense entry")
	}
}

func BenchmarkCSRFolds(b *testing.B) {
	for _, c := range sparseFolds {
		x, y, z := c.sparseFoldData()
		a := olsCSR(x)
		cls, reg := NewKNNClassifier(c.opts()...), NewKNNRegressor(c.opts()...)
		b.Run(c.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if _, err := cls.LeaveOneOutCSR(a, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if _, err := reg.LeaveOneOutCSR(a, z); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestKNNCSRMatchesDenseFolds(t *testing.T) {
	for _, c := range sparseFolds {
		x, y, z := c.sparseFoldData()
		a := olsCSR(x)
		cls, reg := NewKNNClassifier(c.opts()...), NewKNNRegressor(c.opts()...)
		labels, err := cls.LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		predictions, err := reg.LeaveOneOut(x, z)
		if err != nil {
			t.Fatal(err)
		}
		held, err := cls.LeaveOneOutCSR(a, y)
		if err != nil || !slices.Equal(held, labels) {
			t.Fatalf("%s CSR labels differ: %v", c.name, err)
		}
		targets, err := reg.LeaveOneOutCSR(a, z)
		if err != nil || !slices.Equal(targets, predictions) {
			t.Fatalf("%s CSR regression differs: %v", c.name, err)
		}
	}
}
