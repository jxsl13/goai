package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type binaryDensityCase struct {
	name                string
	n, d, groups, flips int
	eps                 float64
	metric              DBSCANMetric
}

var binaryDensityCases = []binaryDensityCase{
	{"duplicates", 2048, 128, 128, 0, .5, DBSCANEuclidean},
	{"flags", 2048, 64, 128, 1, 2.25, DBSCANManhattan},
	{"patches", 2049, 127, 128, 2, 2.1, DBSCANEuclidean},
	{"wide", 2048, 512, 128, 3, 6.25, DBSCANManhattan},
	{"noise", 2048, 256, 2048, 0, 2.1, DBSCANEuclidean},
	{"dense", 1024, 64, 2, 3, 7.25, DBSCANManhattan},
	{"broad", 2048, 128, 64, 10, 4.2, DBSCANEuclidean},
	{"skew", 2048, 129, 64, 2, 4.25, DBSCANManhattan},
}

func (c binaryDensityCase) data() [][]float64 {
	rng := rand.New(rand.NewPCG(3137, 56))
	centers := make([][]float64, c.groups)
	for i := range centers {
		centers[i] = make([]float64, c.d)
		for j := range centers[i] {
			if c.name != "skew" || j >= 64 {
				centers[i][j] = float64(rng.IntN(2))
			}
		}
	}
	x := make([][]float64, c.n)
	for i := range x {
		r := append([]float64(nil), centers[i%c.groups]...)
		for range c.flips {
			j := rng.IntN(c.d)
			r[j] = 1 - r[j]
		}
		if i%29 == 0 && c.flips > 0 {
			for j := range r {
				r[j] = float64(rng.IntN(2))
			}
		}
		x[i] = r
	}
	return x
}
func (c binaryDensityCase) model() *DBSCAN {
	return NewDBSCAN(WithDBSCANEps(c.eps), WithDBSCANMetric(c.metric), WithDBSCANMinSamples(7))
}

func BenchmarkBinaryDBSCAN(b *testing.B) {
	for _, c := range binaryDensityCases {
		b.Run(c.name, func(b *testing.B) {
			x := c.data()
			for b.Loop() {
				if _, err := c.model().Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportBinaryDBSCAN(t *testing.T) {
	dir := os.Getenv("GOAI_DBSCAN_DIR")
	if dir == "" {
		t.Skip("set GOAI_DBSCAN_DIR for comparison")
	}
	for _, c := range binaryDensityCases {
		x := c.data()
		m := c.model()
		labels, err := m.Fit(x)
		if err != nil {
			t.Fatal(err)
		}
		data := make([]float64, 0, 5+c.n*(c.d+2))
		data = append(data, float64(c.n), float64(c.d), c.eps, float64(m.cfg.minSamples), float64(c.metric))
		for _, row := range x {
			data = append(data, row...)
		}
		for _, id := range labels {
			data = append(data, float64(id))
		}
		for _, core := range m.core {
			v := 0.
			if core {
				v = 1
			}
			data = append(data, v)
		}
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		err = binary.Write(f, binary.LittleEndian, data)
		if closeErr := f.Close(); closeErr != nil {
			t.Fatal(closeErr)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
}
