package classic

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

var sparseFolds = []knnFoldCase{
	{"local", 1536, 256, 5, KNNEuclidean, KNNUniform},
	{"taxi", 1536, 512, 7, KNNManhattan, KNNDistance},
	{"scattered", 1024, 512, 5, KNNEuclidean, KNNDistance},
	{"onehot", 2048, 2048, 5, KNNEuclidean, KNNUniform},
	{"sets", 2048, 1024, 7, KNNManhattan, KNNDistance},
	{"mixed", 2048, 512, 9, KNNEuclidean, KNNDistance},
	{"copies", 2048, 256, 5, KNNEuclidean, KNNDistance},
}

func (c knnFoldCase) sparseFoldData() ([][]float64, []int, []float64) {
	x := gmmRows(c.n, c.d)
	rng := rand.New(rand.NewPCG(471, 622))
	switch c.name {
	case "onehot":
		for i, row := range x {
			row[i] = 1
		}
	case "sets", "mixed":
		for i, row := range x {
			count := 6
			if c.name == "mixed" {
				count = i % 12
			}
			for count > 0 {
				j := rng.IntN(c.d)
				if row[j] == 0 {
					row[j] = 1
					count--
				}
			}
		}
	case "copies":
		for i, row := range x {
			row[i%128] = 1
		}
	default:
		x = (densityWorkload{name: c.name, n: c.n, d: c.d}).sparseData()
	}
	y, z := make([]int, c.n), make([]float64, c.n)
	for i := range y {
		y[i] = (i*3 + 1) % 5
		z[i] = math.Sin(float64(i) * .07)
	}
	return x, y, z
}

func BenchmarkSparseFolds(b *testing.B) {
	for _, c := range sparseFolds {
		x, y, z := c.sparseFoldData()
		a := olsCSR(x)
		cls, reg := NewKNNClassifier(c.opts()...), NewKNNRegressor(c.opts()...)
		if err := cls.FitCSR(a, y); err != nil {
			b.Fatal(err)
		}
		b.Run(c.name+"/denseCls", func(b *testing.B) {
			for b.Loop() {
				if _, err := cls.LeaveOneOut(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/denseReg", func(b *testing.B) {
			for b.Loop() {
				if _, err := reg.LeaveOneOut(x, z); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := cls.PredictCSR(a); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSparseFolds(t *testing.T) {
	dir := os.Getenv("GOAI_SPARSE_FOLDS")
	if dir == "" {
		t.Skip("set GOAI_SPARSE_FOLDS to export")
	}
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
		if err := cls.FitCSR(a, y); err != nil {
			t.Fatal(err)
		}
		ordinary, err := cls.PredictCSR(a)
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
		write([]int64{int64(c.n), int64(c.d), int64(c.k), int64(c.metric), int64(c.weights), int64(len(a.Values))})
		for _, v := range [][]int{a.RowPtr, a.ColInd, y, labels, ordinary} {
			for _, i := range v {
				write(int64(i))
			}
		}
		write(a.Values)
		write(z)
		write(predictions)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
