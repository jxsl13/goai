package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type softmaxCase struct {
	name       string
	n, d, k, q int
}

var softmaxCases = []softmaxCase{
	{"tiny", 64, 3, 2, 1},
	{"binary", 4096, 24, 2, 2048},
	{"three", 4000, 20, 3, 1024},
	{"odd", 1027, 17, 4, 513},
	{"many", 2048, 12, 8, 1024},
	{"wide", 2048, 64, 3, 2048},
	{"large", 10000, 32, 5, 4096},
	{"sparse2", 8192, 128, 2, 1024},
	{"sparse3", 4096, 96, 3, 1024},
	{"sparse5", 4096, 64, 5, 1024},
	{"mixed", 2048, 65, 3, 1024},
}

func (tc softmaxCase) data() ([][]float64, []int, [][]float64) {
	rng := rand.New(rand.NewPCG(308, 73))
	x := make([][]float64, tc.n+tc.q)
	y := make([]int, tc.n)
	for i := range x {
		c := i % tc.k
		row := make([]float64, tc.d)
		for j := range row {
			switch tc.name {
			case "sparse2", "sparse3", "sparse5":
				if rng.IntN(32) == 0 {
					row[j] = rng.NormFloat64()
				}
			case "mixed":
				if i%16 == 0 || rng.IntN(32) == 0 {
					row[j] = rng.NormFloat64()
				}
			default:
				row[j] = rng.NormFloat64()
			}
		}
		if tc.name == "sparse2" || tc.name == "sparse3" || tc.name == "sparse5" || tc.name == "mixed" {
			// Vary the signal independently of which features are present.
			row[c] = rng.NormFloat64() + .3
		} else {
			row[c] += .75
		}
		if i < tc.n {
			y[i] = c
		}
		x[i] = row
	}
	return x[:tc.n], y, x[tc.n:]
}
func BenchmarkSoftmaxWorkload(b *testing.B) {
	for _, tc := range softmaxCases {
		x, y, q := tc.data()
		var m SoftmaxRegression
		if err := m.Fit(x, y, tc.k, 100); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.Fit(x, y, tc.k, 100); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProba(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSoftmaxWorkload(t *testing.T) {
	dir := os.Getenv("GOAI_SOFTMAX_DIR")
	if dir == "" {
		t.Skip("set GOAI_SOFTMAX_DIR to export")
	}
	for _, tc := range softmaxCases {
		x, y, q := tc.data()
		var m SoftmaxRegression
		if err := m.Fit(x, y, tc.k, 100); err != nil {
			t.Fatal(err)
		}
		pred, err := m.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		file, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(row []float64) {
			if err := binary.Write(file, binary.LittleEndian, row); err != nil {
				t.Fatal(err)
			}
		}
		for _, row := range x {
			write(row)
		}
		for _, row := range q {
			write(row)
		}
		write(m.W.Storage().F64())
		write(m.B.Storage().F64())
		for _, row := range pred {
			write(row)
		}
		if err := file.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
