package classic

import (
	"cmp"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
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
	{"flags", 4096, 128, 16, 30, 0},
	{"sparseBits", 4096, 512, 16, 30, 0},
	{"partialBits", 2048, 257, 9, 3, 0},
	{"repeatBits", 8192, 256, 16, 30, 0},
	{"wideBits", 2048, 1024, 32, 30, 0},
	{"denseBits", 2048, 256, 8, 30, 0},
}

var lineLloydCases = []lloydCase{
	{"pair", 4096, 1, 2, 100, .5},
	{"three", 8192, 1, 3, 100, .5},
	{"converged", 8192, 1, 32, 1000, 1},
	{"quantize", 4096, 1, 128, 1000, 1},
	{"few", 8192, 1, 5, 100, .5},
	{"bins", 8192, 1, 16, 100, 1},
	{"many", 16384, 1, 64, 100, 1},
	{"palette", 16384, 1, 128, 50, 1},
	{"low", 1024, 1, 32, 100, .25},
	{"partial", 8192, 1, 32, 5, 1},
	{"oneStep", 8192, 1, 32, 1, 1},
	{"orderedTail", 8192, 1, 32, 100, 1},
}

var sparseLloydCases = []lloydCase{
	{"narrow", 4096, 64, 7, 100, -.6},
	{"medium", 4096, 128, 16, 100, -.7},
	{"odd", 4093, 257, 9, 100, -.6},
	{"wide", 4096, 512, 16, 100, -.7},
	{"vocabulary", 2048, 2048, 32, 100, -.7},
	{"many", 2048, 256, 101, 100, -.6},
	{"partial", 4096, 384, 13, 3, -.6},
	{"separated", 4096, 256, 16, 100, -4},
	{"flags", 4096, 128, 16, 30, 0},
	{"control", 2048, 128, 8, 12, .3},
}

func (tc lloydCase) data() ([][]float64, [][]float64) {
	rng := rand.New(rand.NewPCG(1234, 17))
	if tc.gap < 0 {
		x := gmmRows(tc.n, tc.d)
		for i, row := range x {
			row[i%tc.k] = -tc.gap
			if i >= tc.k {
				row[i%tc.k] += .4 * rng.NormFloat64()
				row[rng.IntN(tc.k)] += .6 * rng.NormFloat64()
				for range 6 {
					row[tc.k+rng.IntN(tc.d-tc.k)] = rng.NormFloat64()
				}
			}
		}
		return x, x[:tc.k]
	}
	if tc.gap == 0 {
		x := gmmRows(tc.n, tc.d)
		for i, row := range x {
			if tc.name == "repeatBits" && i >= 128 {
				copy(row, x[i%128])
				continue
			}
			rate := 32
			if tc.name == "denseBits" || tc.name == "repeatBits" {
				rate = 2
			}
			for j := range row {
				if rng.IntN(rate) == 0 {
					row[j] = 1
				}
			}
			// Distinct initial centers, with an overlapping signal on later rows.
			for j := range tc.k {
				row[j] = 0
			}
			row[i%tc.k] = 1
			if i >= tc.k && rng.IntN(3) == 0 {
				row[rng.IntN(tc.k)] = 1
			}
		}
		return x, x[:tc.k]
	}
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
	if tc.name == "orderedTail" {
		slices.SortFunc(x[tc.k:], func(a, b []float64) int { return cmp.Compare(a[0], b[0]) })
	}
	return x, x[:tc.k]
}
func BenchmarkLloydSparse(b *testing.B)   { benchmarkLloydCases(b, sparseLloydCases) }
func TestExportLloydSparse(t *testing.T)  { exportLloydCases(t, sparseLloydCases, KMeans) }
func BenchmarkLloydWorkload(b *testing.B) { benchmarkLloydCases(b, lloydCases) }
func BenchmarkLloydLine(b *testing.B)     { benchmarkLloydCases(b, lineLloydCases) }
func benchmarkLloydCases(b *testing.B, cases []lloydCase) {
	for _, tc := range cases {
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

func TestExportLloyd(t *testing.T)     { exportLloydCases(t, lloydCases, KMeans) }
func TestExportLloydLine(t *testing.T) { exportLloydCases(t, lineLloydCases, KMeans) }
func exportLloydCases(t *testing.T, cases []lloydCase, fit func([][]float64, [][]float64, int) ([][]float64, []int, error)) {
	exportLloydInput(t, cases, lloydCase.data, fit)
}

func exportLloydInput(t *testing.T, cases []lloydCase, dataFor func(lloydCase) ([][]float64, [][]float64), fit func([][]float64, [][]float64, int) ([][]float64, []int, error)) {
	dir := os.Getenv("GOAI_LLOYD_DIR")
	if dir == "" {
		t.Skip("set GOAI_LLOYD_DIR to export")
	}
	for _, tc := range cases {
		x, init := dataFor(tc)
		centers, labels, err := fit(x, init, tc.steps)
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
