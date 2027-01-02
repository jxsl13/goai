package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type densityWorkload struct {
	name   string
	n, d   int
	eps    float64
	metric DBSCANMetric
}

var densityWorkloads = []densityWorkload{
	{"plane", 8192, 2, .25, DBSCANEuclidean},
	{"taxi", 8192, 2, .25, DBSCANManhattan},
	{"volume", 4096, 3, 1.5, DBSCANEuclidean},
	{"four", 4093, 4, .65, DBSCANEuclidean},
	{"five", 4093, 5, .9, DBSCANEuclidean},
	{"street", 4093, 7, 3.8, DBSCANManhattan},
	{"blocks", 4093, 16, 8, DBSCANManhattan},
	{"avenue", 4093, 31, 16, DBSCANManhattan},
	{"six", 4093, 6, 1.3, DBSCANEuclidean},
	{"seven", 4093, 7, .8, DBSCANEuclidean},
	{"nine", 4093, 9, 2.1, DBSCANEuclidean},
	{"ten", 8191, 10, 1.85, DBSCANEuclidean},
	{"twelve", 4096, 12, 2.7, DBSCANEuclidean},
	{"fifteen", 4096, 15, 3.2, DBSCANEuclidean},
	{"noise", 4096, 8, .6, DBSCANEuclidean},
	{"mixed", 4096, 8, 2, DBSCANEuclidean},
	{"dense", 4096, 8, 5, DBSCANEuclidean},
	{"city", 4096, 8, 11, DBSCANManhattan},
	{"packed", 4096, 20, 6, DBSCANEuclidean},
	{"wide", 4096, 20, 25, DBSCANManhattan},
	{"sparse", 4096, 20, 2, DBSCANEuclidean},
}

func (w densityWorkload) model() *DBSCAN {
	return NewDBSCAN(WithDBSCANEps(w.eps), WithDBSCANMetric(w.metric), WithDBSCANMinSamples(7))
}

var lineWorkloads = []densityWorkload{
	{"short", 127, 1, .04, DBSCANEuclidean},
	{"uniform", 8192, 1, .00045, DBSCANEuclidean},
	{"ordered", 8192, 1, .00045, DBSCANEuclidean},
	{"descending", 8192, 1, .00045, DBSCANManhattan},
	{"ties", 8192, 1, .0001, DBSCANEuclidean},
	{"blobs", 8192, 1, .01, DBSCANManhattan},
	{"outlier", 8192, 1, .00045, DBSCANEuclidean},
	{"noise", 8192, 1, .00002, DBSCANEuclidean},
	{"crowded", 8192, 1, .01, DBSCANEuclidean},
}

var sparseDensityCases = []densityWorkload{
	{"localL2", 2048, 256, .39, DBSCANEuclidean},
	{"localL1", 2048, 256, .8, DBSCANManhattan},
	{"wideL2", 2048, 1024, .39, DBSCANEuclidean},
	{"wideL1", 1024, 1024, .8, DBSCANManhattan},
	{"overlap", 2049, 384, .67, DBSCANEuclidean},
	{"many", 4096, 128, .39, DBSCANEuclidean},
	{"smallNorm", 1536, 256, .4, DBSCANEuclidean},
	{"smallL1", 1536, 256, .76, DBSCANManhattan},
	{"halfNorm", 2048, 512, .4, DBSCANEuclidean},
	{"allSmall", 2048, 256, .6, DBSCANEuclidean},
	{"edgeNorm", 2048, 512, .32, DBSCANEuclidean},
	{"scattered", 2048, 512, .45, DBSCANEuclidean},
	{"popular", 2048, 512, .45, DBSCANEuclidean},
	{"scatteredL1", 2048, 512, .83, DBSCANManhattan},
	{"popularL1", 2048, 512, .83, DBSCANManhattan},
	{"spread", 4096, 1024, .55, DBSCANEuclidean},
}

func (w densityWorkload) sparseData() [][]float64 {
	x := gmmRows(w.n, w.d)
	rng := rand.New(rand.NewPCG(917, 43))
	for i, r := range x {
		g := i % min(w.d/2, 128)
		r[g] = 1 + .08*rng.NormFloat64()
		if w.name == "overlap" {
			r[g] = .45 + .03*rng.NormFloat64()
			r[g+128] = .42 + .03*rng.NormFloat64()
			r[g+256] = .5 + .03*rng.NormFloat64()
			continue
		}
		if (w.name == "smallNorm" || w.name == "smallL1") && i%5 == 0 ||
			(w.name == "halfNorm" || w.name == "edgeNorm") && i%2 == 0 || w.name == "allSmall" {
			r[g] = 0
		}
		if w.name == "popular" || w.name == "popularL1" {
			r[w.d-1] = 1
		}
		if w.name == "scattered" || w.name == "scatteredL1" || w.name == "spread" {
			r[g] = 0
		}
		for range 5 {
			j := w.d/2 + rng.IntN(w.d/2)
			scale := .12
			if w.name == "scattered" || w.name == "scatteredL1" || w.name == "spread" {
				scale = .35
			}
			r[j] = scale * rng.NormFloat64()
		}
	}
	return x
}
func BenchmarkSparseDensity(b *testing.B) {
	for _, w := range sparseDensityCases {
		x := w.sparseData()
		b.Run(w.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := w.model().Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
func TestExportSparseDensity(t *testing.T) {
	exportDensity(t, sparseDensityCases, func(w densityWorkload) [][]float64 { return w.sparseData() }, (*DBSCAN).Fit)
}

func (w densityWorkload) data() [][]float64 {
	if w.d != 1 || w.name == "blobs" {
		x, _ := spatialData(w.n, w.d)
		return x
	}
	rng := rand.New(rand.NewPCG(19, 5))
	values := make([]float64, w.n)
	for i := range values {
		values[i] = rng.Float64()
		if w.name == "ties" {
			values[i] = float64(rng.IntN(512))
		}
	}
	switch w.name {
	case "ordered", "descending":
		slices.Sort(values)
		if w.name == "descending" {
			slices.Reverse(values)
		}
	case "outlier":
		values[0] = 1e9
	}
	x := make([][]float64, w.n)
	for i := range x {
		x[i] = values[i : i+1]
	}
	return x
}

func BenchmarkLineDBSCAN(b *testing.B)     { benchmarkDensity(b, lineWorkloads) }
func BenchmarkDBSCANWorkload(b *testing.B) { benchmarkDensity(b, densityWorkloads) }
func benchmarkDensity(b *testing.B, cases []densityWorkload) {
	for _, w := range cases {
		b.Run(w.name, func(b *testing.B) {
			x := w.data()
			for b.Loop() {
				if _, err := w.model().Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportLineDBSCAN(t *testing.T) {
	exportDensity(t, lineWorkloads, densityWorkload.data, (*DBSCAN).Fit)
}
func TestExportDBSCANWorkload(t *testing.T) {
	exportDensity(t, densityWorkloads, densityWorkload.data, (*DBSCAN).Fit)
}
func exportDensity(t *testing.T, cases []densityWorkload, dataFor func(densityWorkload) [][]float64, fit func(*DBSCAN, [][]float64) ([]int, error)) {
	dir := os.Getenv("GOAI_DBSCAN_DIR")
	if dir == "" {
		t.Skip("set GOAI_DBSCAN_DIR to export fixtures")
	}
	for _, w := range cases {
		x := dataFor(w)
		m := w.model()
		labels, err := fit(m, x)
		if err != nil {
			t.Fatal(err)
		}
		data := []float64{float64(w.n), float64(w.d), w.eps, float64(m.cfg.minSamples), float64(w.metric)}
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
		f, err := os.Create(filepath.Join(dir, w.name+".bin"))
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
