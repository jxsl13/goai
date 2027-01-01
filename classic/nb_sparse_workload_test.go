package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

var sparseNBCases = []nbCase{
	{"binarySparse", 2048, 256, 2, 1024},
	{"topics", 4096, 512, 8, 1024},
	{"wideSparse", 2048, 2048, 8, 1024},
	{"manySparse", 4096, 256, 32, 1024},
	{"oddSparse", 2049, 385, 5, 513},
	{"overlap", 4096, 256, 4, 1024},
	{"soft", 2048, 512, 8, 1024},
	{"control", 2048, 256, 8, 1024},
}

func (tc nbCase) sparseData() ([][]float64, []int, [][]float64) {
	rng := rand.New(rand.NewPCG(313, 711))
	x := gmmRows(tc.n+tc.q, tc.d)
	y := make([]int, tc.n)
	for i, row := range x {
		c := i % tc.k
		if i < tc.n {
			y[i] = c*7 - 13
		}
		if tc.name == "control" || (tc.name == "soft" && i < tc.n) {
			for j := range row {
				row[j] = rng.NormFloat64()
			}
			row[c] += .5
			continue
		}
		if tc.name != "overlap" {
			row[c] = 1 + .1*rng.NormFloat64()
		}
		for range 6 {
			col := tc.k + rng.IntN(tc.d-tc.k)
			if tc.name == "overlap" {
				col = rng.IntN(tc.d)
			}
			row[col] = rng.NormFloat64()
		}
	}
	return x[:tc.n], y, x[tc.n:]
}

func BenchmarkSparseNB(b *testing.B) {
	for _, tc := range sparseNBCases {
		x, y, q := tc.sparseData()
		m := NewGaussianNB()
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
		b.Run(tc.name+"/labels", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.Predict(q); err != nil {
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

func TestExportSparseNB(t *testing.T) {
	exportSparseNB(t, func(m *GaussianNB, x [][]float64, y []int, q [][]float64) ([]int, [][]float64, error) {
		if err := m.Fit(x, y); err != nil {
			return nil, nil, err
		}
		labels, err := m.Predict(q)
		if err != nil {
			return nil, nil, err
		}
		probs, err := m.PredictProba(q)
		return labels, probs, err
	})
}

func exportSparseNB(t *testing.T, run func(*GaussianNB, [][]float64, []int, [][]float64) ([]int, [][]float64, error)) {
	dir := os.Getenv("GOAI_SPARSE_NB")
	if dir == "" {
		t.Skip("set GOAI_SPARSE_NB to export")
	}
	for _, tc := range sparseNBCases {
		x, y, q := tc.sparseData()
		m := NewGaussianNB()
		labels, probs, err := run(m, x, y, q)
		if err != nil {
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
		write([]int64{int64(tc.n), int64(tc.d), int64(tc.k), int64(tc.q)})
		for _, matrix := range [][][]float64{x, q, m.Theta(), m.Sigma(), probs} {
			for _, row := range matrix {
				write(row)
			}
		}
		for _, v := range labels {
			write(int64(v))
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
