package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type sparsePCACase struct {
	name                   string
	n, d, k, active, draws int
}

var sparsePCACases = []sparsePCACase{
	{"narrow", 16384, 64, 8, 64, 4},
	{"tall", 8192, 192, 12, 192, 7},
	{"scattered", 4096, 384, 12, 384, 8},
	{"inactive", 2048, 768, 8, 128, 6},
	{"wide", 128, 4096, 8, 4096, 12},
	{"offset", 4096, 128, 8, 128, 5},
	{"control", 2048, 128, 8, 128, 0},
}

func (tc sparsePCACase) data() [][]float64 {
	x := gmmRows(tc.n, tc.d)
	rng := rand.New(rand.NewPCG(792, 171))
	for _, row := range x {
		if tc.draws == 0 {
			for j := range row {
				row[j] = rng.NormFloat64()
			}
			continue
		}
		for range tc.draws {
			j := rng.IntN(tc.active) * tc.d / tc.active
			row[j] = (1 + float64(j)/float64(tc.d)) * rng.NormFloat64()
		}
		if tc.name == "offset" {
			row[0] = 1e6 + .2*rng.NormFloat64()
		}
	}
	return x
}

func BenchmarkSparsePCA(b *testing.B) {
	for _, tc := range sparsePCACases {
		x := tc.data()
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				var p PCA
				if err := p.Fit(x, tc.k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func exportSparsePCA(t *testing.T, fit func(*PCA, [][]float64, int) error) {
	dir := os.Getenv("GOAI_SPARSE_PCA")
	if dir == "" {
		t.Skip("set GOAI_SPARSE_PCA to export")
	}
	for _, tc := range sparsePCACases {
		x := tc.data()
		var p PCA
		if err := fit(&p, x, tc.k); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(tc.n), int64(tc.d), int64(tc.k)})
		for _, r := range x {
			write(r)
		}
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

func TestExportSparsePCA(t *testing.T) { exportSparsePCA(t, (*PCA).Fit) }
