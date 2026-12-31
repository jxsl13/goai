package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type binaryCase struct {
	name             string
	n, d, k, q, rate int
	metric           KNNMetric
}

var binaryCases = []binaryCase{
	{"short", 2048, 32, 5, 128, 2, KNNEuclidean},
	{"word", 4096, 64, 5, 256, 2, KNNManhattan},
	{"tail", 2049, 127, 7, 129, 2, KNNEuclidean},
	{"dense", 4096, 256, 5, 256, 2, KNNEuclidean},
	{"sparse", 4096, 512, 9, 128, 32, KNNManhattan},
	{"image", 2048, 784, 5, 128, 4, KNNEuclidean},
	{"wide", 2048, 1024, 5, 128, 2, KNNEuclidean},
	{"largeK", 2048, 128, 512, 64, 4, KNNManhattan},
}

func (c binaryCase) data() ([][]float64, []int, [][]float64) {
	rng := rand.New(rand.NewPCG(95, 421))
	x := make([][]float64, c.n+c.q)
	y := make([]int, c.n)
	for i := range x {
		x[i] = make([]float64, c.d)
		for j := range x[i] {
			if rng.IntN(c.rate) == 0 {
				x[i][j] = 1
			}
		}
		if i < c.n {
			y[i] = rng.IntN(7)
		}
	}
	return x[:c.n], y, x[c.n:]
}

func BenchmarkBinaryKNN(b *testing.B) {
	for _, c := range binaryCases {
		x, y, q := c.data()
		m := NewKNNClassifier(WithKNNK(c.k), WithKNNMetric(c.metric))
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		b.Run(c.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportBinaryKNN(t *testing.T) {
	dir := os.Getenv("GOAI_BINARY_KNN_DIR")
	if dir == "" {
		t.Skip("set GOAI_BINARY_KNN_DIR to export")
	}
	for _, c := range binaryCases {
		x, y, q := c.data()
		m := NewKNNClassifier(WithKNNK(c.k), WithKNNMetric(c.metric))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(q)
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
		write([]int64{int64(c.n), int64(c.d), int64(c.k), int64(c.q), int64(c.metric)})
		row := make([]byte, c.d)
		for _, set := range [][][]float64{x, q} {
			for _, r := range set {
				for j, v := range r {
					row[j] = byte(v)
				}
				write(row)
			}
		}
		for _, set := range [][]int{y, pred} {
			for _, v := range set {
				write(int32(v))
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
