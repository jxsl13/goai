package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type gramCase struct {
	name    string
	n, d, k int
}

var gramCases = []gramCase{
	{"small", 1024, 16, 5},
	{"medium", 4000, 40, 10},
	{"tall", 20000, 100, 10},
	{"edge", 4097, 97, 13},
	{"odd", 2051, 129, 24},
	{"square", 512, 128, 20},
	{"wide", 1024, 256, 32},
	{"full", 2048, 384, 32},
	{"sparse", 4096, 128, 12},
}

func (c gramCase) data() ([][]float64, []float64) {
	x, y, _ := (olsCase{c.name, c.n, c.d, 0, c.name == "sparse"}).data()
	return x, y
}

func BenchmarkGramFit(b *testing.B) {
	for _, c := range gramCases {
		x, y := c.data()
		b.Run(c.name+"/ols", func(b *testing.B) {
			for b.Loop() {
				var m LinearRegression
				if err := m.Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/pca", func(b *testing.B) {
			for b.Loop() {
				var m PCA
				if err := m.Fit(x, c.k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportGramFit(t *testing.T) {
	dir := os.Getenv("GOAI_GRAM_DIR")
	if dir == "" {
		t.Skip("set GOAI_GRAM_DIR for external comparison")
	}
	for _, c := range gramCases {
		x, y := c.data()
		var m LinearRegression
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		var p PCA
		if err := p.Fit(x, c.k); err != nil {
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
		write([]int64{int64(c.n), int64(c.d), int64(c.k)})
		for _, r := range x {
			write(r)
		}
		write(y)
		write(m.Coef)
		write(m.Intercept)
		write(p.Mean)
		write(p.ExplainedVariance)
		for _, r := range p.Components {
			write(r)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
