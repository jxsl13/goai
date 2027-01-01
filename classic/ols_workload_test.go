package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type olsCase struct {
	name    string
	n, d, q int
	sparse  bool
}

var olsCases = []olsCase{
	{"flags", 4096, 64, 512, false},
	{"oddflags", 8193, 127, 512, false},
	{"denseflags", 4096, 256, 512, false},
	{"sparseflags", 8192, 192, 512, true},
	{"wideflags", 2048, 384, 512, false},
	{"gaussian", 2048, 384, 512, false},
	{"tiny", 32, 3, 1, false},
	{"small", 256, 16, 128, false},
	{"odd", 1027, 33, 513, false},
	{"medium", 4096, 64, 2048, false},
	{"tall", 20000, 100, 4096, false},
	{"wide", 1024, 256, 256, false},
	{"sparse", 8192, 128, 2048, true},
	{"rare", 4096, 256, 1024, true},
}

var olsSparseCases = []olsCase{
	{"diagonal", 4096, 256, 256, true},
	{"local", 4096, 384, 256, true},
	{"window", 3072, 512, 256, true},
	{"blocks", 4096, 768, 256, true},
	{"long", 4608, 1536, 256, true},
	{"edges", 2049, 257, 129, true},
	{"scattered", 2048, 384, 256, true},
	{"random", 3072, 512, 256, true},
	{"rare", 4096, 256, 1024, true},
	{"dense", 1024, 256, 256, false},
}

func (tc olsCase) data() ([][]float64, []float64, [][]float64) {
	binary := strings.HasSuffix(tc.name, "flags")
	rate := 2
	if tc.sparse {
		rate = 16
	}
	rng := rand.New(rand.NewPCG(73, 5))
	rows := make([][]float64, tc.n+tc.q)
	y := make([]float64, tc.n)
	width := 0
	switch tc.name {
	case "diagonal":
		width = 1
	case "local", "long":
		width = 5
	case "window":
		width = 16
	case "blocks":
		width = 8
	case "edges":
		width = 3
	}
	for i := range rows {
		x := make([]float64, tc.d)
		var v float64
		if width != 0 {
			start := i % tc.d
			if tc.name == "blocks" {
				start -= start % width
			}
			for j := start; j < min(start+width, tc.d); j++ {
				x[j] = rng.NormFloat64()
				v += x[j] * float64(j%7-3)
			}
		} else {
			for j := range x {
				if binary {
					if rng.IntN(rate) == 0 {
						x[j] = 1
						v += float64(j%7 - 3)
					}
				} else if !tc.sparse || i%tc.d == j || rng.IntN(tc.d) < 4 {
					x[j] = rng.NormFloat64()
					v += x[j] * float64(j%7-3)
				}
			}
		}
		rows[i] = x
		if i < tc.n {
			y[i] = .4 + v + .05*rng.NormFloat64()
		}
	}
	return rows[:tc.n], y, rows[tc.n:]
}
func BenchmarkOLSWorkload(b *testing.B) { benchmarkOLS(b, olsCases) }
func BenchmarkOLSSparse(b *testing.B)   { benchmarkOLS(b, olsSparseCases) }
func benchmarkOLS(b *testing.B, cases []olsCase) {
	for _, tc := range cases {
		x, y, q := tc.data()
		var m LinearRegression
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

func TestExportOLS(t *testing.T)       { exportOLS(t, olsCases, false) }
func TestExportOLSSparse(t *testing.T) { exportOLS(t, olsSparseCases, false) }
func exportOLS(t *testing.T, cases []olsCase, csr bool) {
	dir := os.Getenv("GOAI_OLS_DIR")
	if dir == "" {
		t.Skip("set GOAI_OLS_DIR to export")
	}
	for _, tc := range cases {
		x, y, q := tc.data()
		var m LinearRegression
		var pred []float64
		var err error
		if csr {
			if err = m.FitCSR(olsCSR(x), y); err == nil {
				pred, err = m.PredictCSR(olsCSR(q))
			}
		} else {
			if err = m.Fit(x, y); err == nil {
				pred, err = m.Predict(q)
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
		write(y)
		for _, row := range q {
			write(row)
		}
		write(m.Coef)
		write([]float64{m.Intercept})
		write(pred)
		if err := file.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
