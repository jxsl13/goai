package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type lloydCase struct {
	name           string
	n, d, k, steps int
	gap            float64
}

var lloydCases = []lloydCase{
	{"tiny", 128, 2, 3, 100, 1},
	{"plane", 8192, 2, 16, 100, 2},
	{"low", 4096, 4, 64, 100, 1},
	{"overlap", 4000, 20, 8, 100, .25},
	{"separated", 4000, 20, 8, 100, 3},
	{"many", 16384, 32, 32, 100, .45},
	{"wide", 8192, 128, 8, 100, .15},
	{"odd", 4099, 37, 13, 100, .3},
	{"singleStep", 4096, 16, 16, 1, .5},
	{"partial", 4096, 16, 16, 8, .5},
}

func (tc lloydCase) data() ([][]float64, [][]float64) {
	rng := rand.New(rand.NewPCG(1234, 17))
	centers := gmmRows(tc.k, tc.d)
	for _, center := range centers {
		for j := range center {
			center[j] = rng.NormFloat64() * tc.gap
		}
	}
	x := gmmRows(tc.n, tc.d)
	for i, row := range x {
		for j := range row {
			row[j] = centers[i%tc.k][j] + rng.NormFloat64()
		}
	}
	return x, x[:tc.k]
}
func BenchmarkLloydWorkload(b *testing.B) {
	for _, tc := range lloydCases {
		x, init := tc.data()
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if _, _, err := KMeans(x, init, tc.steps); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportLloyd(t *testing.T) {
	dir := os.Getenv("GOAI_LLOYD_DIR")
	if dir == "" {
		t.Skip("set GOAI_LLOYD_DIR to export")
	}
	for _, tc := range lloydCases {
		x, init := tc.data()
		centers, labels, err := KMeans(x, init, tc.steps)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v []float64) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]float64{float64(tc.n), float64(tc.d), float64(tc.k), float64(tc.steps)})
		for _, matrix := range [][][]float64{x, centers} {
			for _, row := range matrix {
				write(row)
			}
		}
		y := make([]float64, len(labels))
		for i, v := range labels {
			y[i] = float64(v)
		}
		write(y)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
