package classic

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type knnFoldCase struct {
	name    string
	n, d, k int
	metric  KNNMetric
	weights KNNWeights
}

var knnFolds = []knnFoldCase{
	{"tiny", 32, 4, 3, KNNEuclidean, KNNUniform},
	{"line", 4096, 1, 5, KNNEuclidean, KNNDistance},
	{"plane", 2048, 2, 7, KNNManhattan, KNNUniform},
	{"space", 1024, 4, 5, KNNEuclidean, KNNDistance},
	{"medium", 1024, 16, 5, KNNEuclidean, KNNUniform},
	{"wide", 1024, 64, 5, KNNEuclidean, KNNDistance},
	{"l1", 1024, 33, 7, KNNManhattan, KNNDistance},
	{"repeated", 2048, 32, 5, KNNEuclidean, KNNDistance},
	{"all", 512, 8, 511, KNNEuclidean, KNNUniform},
}

func (c knnFoldCase) data() ([][]float64, []int, []float64) {
	x, _ := knnGeometryData(c.n, c.d, "uniform")
	y, z := make([]int, c.n), make([]float64, c.n)
	for i, r := range x {
		if c.name == "repeated" {
			copy(r, x[i%64])
		}
		v := math.Sin(7 * r[0])
		if c.d > 1 {
			v += r[1] - .5
		}
		z[i] = v
		if v > 0 {
			y[i] = 1
		}
	}
	return x, y, z
}

func (c knnFoldCase) opts() []KNNOption {
	return []KNNOption{WithKNNK(c.k), WithKNNMetric(c.metric), WithKNNWeights(c.weights)}
}

func BenchmarkKNNLeaveOneOut(b *testing.B) {
	for _, c := range knnFolds {
		x, y, z := c.data()
		opts := c.opts()
		b.Run(c.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				if _, err := NewKNNClassifier(opts...).LeaveOneOut(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				if _, err := NewKNNRegressor(opts...).LeaveOneOut(x, z); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportKNNLeaveOneOut(t *testing.T) {
	dir := os.Getenv("GOAI_KNN_LOO_DIR")
	if dir == "" {
		t.Skip("set GOAI_KNN_LOO_DIR for comparison")
	}
	for _, c := range knnFolds {
		x, y, z := c.data()
		a, err := NewKNNClassifier(c.opts()...).LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		b, err := NewKNNRegressor(c.opts()...).LeaveOneOut(x, z)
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
		write([]int64{int64(c.n), int64(c.d), int64(c.k), int64(c.metric), int64(c.weights)})
		for _, r := range x {
			write(r)
		}
		for _, labels := range [][]int{y, a} {
			for _, v := range labels {
				write(int64(v))
			}
		}
		write(z)
		write(b)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// Reuse the fold input arrays, moving the hole one row at a time.
// The relative order of every remaining row stays unchanged.
func knnRefits[T float64 | int](t testing.TB, x [][]float64, y []T, m ensembleEstimator[T]) []T {
	train := slices.Clone(x[1:])
	target := slices.Clone(y[1:])
	out := make([]T, len(y))
	for i := range x {
		if i > 0 {
			train[i-1], target[i-1] = x[i-1], y[i-1]
		}
		if err := m.Fit(train, target); err != nil {
			t.Fatal(err)
		}
		v, err := m.Predict(x[i : i+1])
		if err != nil {
			t.Fatal(err)
		}
		out[i] = v[0]
	}
	return out
}

func BenchmarkKNNRefits(b *testing.B) {
	for _, c := range knnFolds {
		if c.n > 1024 {
			continue
		}
		x, y, z := c.data()
		opts := c.opts()
		b.Run(c.name+"/cls", func(b *testing.B) {
			for b.Loop() {
				knnRefits(b, x, y, NewKNNClassifier(opts...))
			}
		})
		b.Run(c.name+"/reg", func(b *testing.B) {
			for b.Loop() {
				knnRefits(b, x, z, NewKNNRegressor(opts...))
			}
		})
	}
}

func TestKNNLeaveOneOutWorkloads(t *testing.T) {
	if os.Getenv("GOAI_KNN_LOO_REFITS") == "" {
		t.Skip("set GOAI_KNN_LOO_REFITS to check all benchmark folds")
	}
	for _, c := range knnFolds {
		x, y, z := c.data()
		cls, reg := NewKNNClassifier(c.opts()...), NewKNNRegressor(c.opts()...)
		a, err := cls.LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		b, err := reg.LeaveOneOut(x, z)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, knnRefits(t, x, y, cls)) {
			t.Fatalf("%s classifier", c.name)
		}
		ref := knnRefits(t, x, z, reg)
		var worst float64
		for i, v := range ref {
			worst = max(worst, math.Abs(v-b[i]))
		}
		if !(worst <= 1e-12) {
			t.Fatalf("%s regression error %g", c.name, worst)
		}
		t.Logf("%s: %d rows, labels identical, maximum regression error %g", c.name, c.n, worst)
	}
}
