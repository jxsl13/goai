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

var softmaxLocal = []softmaxCase{
	{"binaryLocal", 8192, 256, 2, 1024},
	{"wideLocal", 12288, 512, 2, 1024},
	{"threeLocal", 6144, 128, 3, 1024},
	{"fiveLocal", 5120, 96, 5, 1024},
	{"blocks", 4096, 128, 4, 512},
	{"sparse2", 8192, 128, 2, 1024},
	{"sparse3", 4096, 96, 3, 1024},
	{"mixed", 2048, 65, 3, 1024},
	{"wide", 2048, 64, 3, 2048},
}

func (tc softmaxCase) data() ([][]float64, []int, [][]float64) {
	rng := rand.New(rand.NewPCG(308, 73))
	x := make([][]float64, tc.n+tc.q)
	y := make([]int, tc.n)
	for i := range x {
		c := i % tc.k
		row := make([]float64, tc.d)
		switch tc.name {
		case "binaryLocal", "wideLocal", "threeLocal", "fiveLocal", "blocks":
			start := (i / tc.k) % tc.d
			if tc.name == "blocks" {
				start -= start % 8
			}
			for j := start; j < min(start+8, tc.d); j++ {
				row[j] = rng.NormFloat64()
			}
			row[min(start+c, tc.d-1)] += .25
		default:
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
		}
		if i < tc.n {
			y[i] = c
		}
		x[i] = row
	}
	return x[:tc.n], y, x[tc.n:]
}
func BenchmarkSoftmaxWorkload(b *testing.B) { benchmarkSoftmaxCases(b, softmaxCases) }
func BenchmarkSoftmaxLocal(b *testing.B)    { benchmarkSoftmaxCases(b, softmaxLocal) }
func benchmarkSoftmaxCases(b *testing.B, cases []softmaxCase) {
	for _, tc := range cases {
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

func TestExportSoftmaxWorkload(t *testing.T) { exportSoftmaxCases(t, softmaxCases, false) }
func TestExportSoftmaxLocal(t *testing.T)    { exportSoftmaxCases(t, softmaxLocal, false) }
func TestExportSoftmaxCSR(t *testing.T)      { exportSoftmaxCases(t, softmaxLocal, true) }
func exportSoftmaxCases(t *testing.T, cases []softmaxCase, csr bool) {
	dir := os.Getenv("GOAI_SOFTMAX_DIR")
	if dir == "" {
		t.Skip("set GOAI_SOFTMAX_DIR to export")
	}
	for _, tc := range cases {
		x, y, q := tc.data()
		var m SoftmaxRegression
		var err error
		var pred [][]float64
		if csr {
			if err = m.FitCSR(olsCSR(x), y, tc.k, 100); err == nil {
				pred, err = m.PredictProbaCSR(olsCSR(q))
			}
		} else {
			if err = m.Fit(x, y, tc.k, 100); err == nil {
				pred, err = m.PredictProba(q)
			}
		}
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

func BenchmarkSoftmaxCSR(b *testing.B) {
	for _, tc := range softmaxLocal {
		x, y, q := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		var m SoftmaxRegression
		if err := m.FitCSR(train, y, tc.k, 100); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.FitCSR(train, y, tc.k, 100); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProbaCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
