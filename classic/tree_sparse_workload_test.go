package classic

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type sparseTreeCase struct {
	name                  string
	n, d, k, draws, depth int
	criterion             Criterion
}

var sparseTreeCases = []sparseTreeCase{
	{"topics", 4096, 256, 8, 6, 12, Gini},
	{"wide", 2048, 1024, 5, 5, 12, Gini},
	{"signed", 4096, 128, 3, 7, 9, Gini},
	{"entropy", 2048, 256, 8, 5, 10, Entropy},
	{"quantized", 4096, 256, 4, 8, 12, Gini},
	{"noisy", 2048, 192, 3, 5, 14, Gini},
	{"control", 1024, 64, 3, 0, 9, Gini},
}

func (tc sparseTreeCase) data() ([][]float64, []int, [][]float64, []int) {
	rng := rand.New(rand.NewPCG(1234, 733))
	x := gmmRows(tc.n+1024, tc.d)
	y := make([]int, len(x))
	for i, r := range x {
		c := rng.IntN(tc.k)
		y[i] = 7*c - 13
		if tc.draws == 0 {
			for j := range r {
				r[j] = rng.NormFloat64()
			}
			r[c] += 2
			continue
		}
		if tc.name != "noisy" {
			r[c] = 1 + rng.Float64()
			if tc.name == "signed" {
				r[c] *= rng.NormFloat64()
			}
		}
		for range tc.draws {
			j := rng.IntN(tc.d)
			v := rng.NormFloat64()
			if tc.name == "quantized" {
				v = math.Round(v)
			}
			r[j] = v
		}
	}
	return x[:tc.n], y[:tc.n], x[tc.n:], y[tc.n:]
}
func (tc sparseTreeCase) model() *DecisionTreeClassifier {
	return NewDecisionTreeClassifier(WithMaxDepth(tc.depth), WithCriterion(tc.criterion))
}
func BenchmarkSparseCART(b *testing.B) {
	for _, tc := range sparseTreeCases {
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
func exportSparseTree(t *testing.T, fit func(*DecisionTreeClassifier, [][]float64, []int) error) {
	dir := os.Getenv("GOAI_CART_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_CART_SPARSE to export")
	}
	for _, tc := range sparseTreeCases {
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
		write([]int64{int64(tc.n), int64(tc.d), int64(len(q)), int64(tc.depth), int64(tc.criterion), int64(treeSize(m.root))})
		for _, data := range [][][]float64{x, q} {
			for _, r := range data {
				write(r)
			}
		}
		for _, a := range [][]int{y, z, pred} {
			for _, v := range a {
				write(int64(v))
			}
		}
		var visit func(*cartNode)
		visit = func(node *cartNode) {
			write([]int64{int64(node.feature), int64(node.predClass)})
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
func TestExportSparseCART(t *testing.T) { exportSparseTree(t, (*DecisionTreeClassifier).Fit) }
