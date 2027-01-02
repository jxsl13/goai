package classic

import (
	"math/rand/v2"
	"testing"
)

// Use odd group counts and partial groups to exercise border and
// noise assignment. Radii avoid square-root rounding ambiguities in
// the independent distance implementations.
var setDensityCases = []densityWorkload{
	{"single", 2048, 1024, 1.1, DBSCANEuclidean},
	{"uneven", 2048, 1024, 1.1, DBSCANManhattan},
	{"copies", 2048, 1024, .75, DBSCANManhattan},
	{"pairs", 2048, 512, 1.6, DBSCANEuclidean},
	{"tags", 2048, 512, 4.1, DBSCANManhattan},
	{"variable", 2048, 512, 1.8, DBSCANEuclidean},
	{"empty", 1025, 256, 1.25, DBSCANManhattan},
	{"broad", 1024, 512, 3.55, DBSCANEuclidean},
	{"common", 1024, 512, 2.1, DBSCANManhattan},
	{"wideSets", 2048, 2048, 2.1, DBSCANEuclidean},
}

func (w densityWorkload) setData() [][]float64 {
	rng := rand.New(rand.NewPCG(337, 999))
	x := gmmRows(w.n, w.d)
	for i, row := range x {
		g := i % 113
		switch w.name {
		case "single":
			row[i%w.d] = 1
		case "uneven":
			col := i % w.d
			if i%3 == 0 {
				col = i % 73
			}
			row[col] = 1
		case "copies":
			for j := range 5 {
				row[g*5+j] = 1
			}
		case "pairs":
			row[g] = 1
			row[128+rng.IntN(w.d-128)] = 1
		case "variable", "empty":
			count := 1 + rng.IntN(9)
			if w.name == "empty" && i%5 == 0 {
				count = 0
			}
			for range count {
				row[rng.IntN(w.d)] = 1
			}
		case "common":
			row[0] = 1
			row[g+1] = 1
			row[128+rng.IntN(w.d-128)] = 1
		default:
			for j := range 3 {
				row[3*g+j] = 1
			}
			count := 2
			if w.name == "broad" {
				count = 3
			}
			if i%19 == 0 {
				count++
			}
			for range count {
				row[340+rng.IntN(w.d-340)] = 1
			}
		}
	}
	return x
}

func BenchmarkSetDBSCAN(b *testing.B) {
	for _, w := range setDensityCases {
		x := w.setData()
		a := olsCSR(x)
		b.Run(w.name+"/dense", func(b *testing.B) {
			for b.Loop() {
				if _, err := w.model().Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(w.name+"/csr", func(b *testing.B) {
			for b.Loop() {
				if _, err := w.model().FitCSR(a); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSetDBSCAN(t *testing.T) {
	exportDensity(t, setDensityCases, densityWorkload.setData, func(m *DBSCAN, x [][]float64) ([]int, error) { return m.FitCSR(olsCSR(x)) })
}
func TestExportDenseSets(t *testing.T) {
	exportDensity(t, setDensityCases, densityWorkload.setData, (*DBSCAN).Fit)
}
