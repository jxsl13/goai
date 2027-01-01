package classic

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type sparseRegCase struct {
	name               string
	n, d, draws, depth int
}

var sparseRegCases = []sparseRegCase{
	{"narrow", 4096, 64, 4, 10},
	{"topics", 4096, 256, 6, 12},
	{"wide", 2048, 1024, 5, 12},
	{"quantized", 4096, 256, 8, 12},
	{"noisy", 2048, 192, 5, 14},
	{"offset", 1024, 128, 5, 8},
	{"control", 1024, 64, 0, 9},
}

func (tc sparseRegCase) data() ([][]float64, []float64, [][]float64, []float64) {
	rng := rand.New(rand.NewPCG(1234, 733))
	x := gmmRows(tc.n+1024, tc.d)
	y := make([]float64, len(x))
	for i, r := range x {
		if tc.draws == 0 {
			for j := range r {
				r[j] = rng.NormFloat64()
			}
		} else {
			for range tc.draws {
				j := rng.IntN(tc.d)
				v := rng.NormFloat64()
				if tc.name == "quantized" {
					v = math.Round(v)
				}
				r[j] = v
			}
			if tc.name != "noisy" {
				r[rng.IntN(5)] = rng.NormFloat64()
			}
		}
		y[i] = 3*r[0] - 2*r[1] + r[2]*r[3] + .25*rng.NormFloat64()
		if tc.name == "offset" {
			y[i] += 1e6
		}
	}
	return x[:tc.n], y[:tc.n], x[tc.n:], y[tc.n:]
}

func (tc sparseRegCase) model() *DecisionTreeRegressor {
	return NewDecisionTreeRegressor(WithMaxDepth(tc.depth))
}

func BenchmarkSparseRegTree(b *testing.B) {
	for _, tc := range sparseRegCases {
		x, y, _, _ := tc.data()
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func exportSparseRegTree(t *testing.T, fit func(*DecisionTreeRegressor, [][]float64, []float64) error) {
	dir := os.Getenv("GOAI_REG_TREE")
	if dir == "" {
		t.Skip("set GOAI_REG_TREE to export")
	}
	for _, tc := range sparseRegCases {
		x, y, q, z := tc.data()
		m := tc.model()
		if err := fit(m, x, y); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(q)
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
		write([]int64{int64(tc.n), int64(tc.d), int64(len(q)), int64(tc.depth), int64(treeSize(m.root))})
		for _, data := range [][][]float64{x, q} {
			for _, r := range data {
				write(r)
			}
		}
		for _, a := range [][]float64{y, z, pred} {
			write(a)
		}
		var visit func(*cartNode)
		visit = func(node *cartNode) {
			write(int64(node.feature))
			write(node.value)
			write(node.threshold)
			write(node.leaf)
			if !node.leaf {
				visit(node.left)
				visit(node.right)
			}
		}
		visit(m.root)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestExportSparseRegTree(t *testing.T) { exportSparseRegTree(t, (*DecisionTreeRegressor).Fit) }
