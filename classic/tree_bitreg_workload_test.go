package classic

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type bitRegressionCase struct {
	name       string
	n, d, rate int
}

var bitRegressionCases = []bitRegressionCase{
	{"flags", 4096, 64, 2}, {"odd", 2051, 127, 4}, {"sparse", 2048, 512, 32},
	{"dense", 2048, 256, 2}, {"continuous", 2048, 64, 0},
}

func (c bitRegressionCase) data() ([][]float64, []float64) {
	rng := rand.New(rand.NewPCG(719, 210))
	x := gmmRows(c.n+512, c.d)
	y := make([]float64, len(x))
	for i, r := range x {
		for j := range r {
			if c.rate == 0 {
				r[j] = rng.NormFloat64()
			} else if rng.IntN(c.rate) == 0 {
				r[j] = 1
			}
		}
		y[i] = 3*r[0] - 2*r[1] + r[2]*r[3] + .25*rng.NormFloat64()
	}
	return x, y
}

func (c bitRegressionCase) fit(t testing.TB, x [][]float64, y []float64, forest bool) (*DecisionTreeRegressor, *RandomForestRegressor) {
	if forest {
		m := NewRandomForestRegressor(WithNumTrees(8), WithSeed(38), WithForestMaxDepth(12))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		return nil, m
	}
	m := NewDecisionTreeRegressor(WithMaxDepth(12))
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	return m, nil
}

func BenchmarkBitRegression(b *testing.B) {
	for _, c := range bitRegressionCases {
		x, y := c.data()
		for _, forest := range []bool{false, true} {
			name := "tree"
			if forest {
				name = "forest"
			}
			b.Run(c.name+"/"+name, func(b *testing.B) {
				for b.Loop() {
					c.fit(b, x[:c.n], y[:c.n], forest)
				}
			})
		}
	}
}

func TestExportBitRegression(t *testing.T) {
	dir := os.Getenv("GOAI_BIT_REG_DIR")
	if dir == "" {
		t.Skip("set GOAI_BIT_REG_DIR for comparisons")
	}
	for _, c := range bitRegressionCases {
		x, y := c.data()
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(c.n), int64(c.d)})
		for _, row := range x {
			write(row)
		}
		write(y)
		for _, forest := range []bool{false, true} {
			tree, rf := c.fit(t, x[:c.n], y[:c.n], forest)
			h := sha256.New()
			var pred []float64
			if forest {
				for _, root := range rf.trees.roots {
					fmt.Fprintln(h, root)
				}
				for _, node := range rf.trees.nodes {
					fmt.Fprintln(h, node)
				}
				pred, err = rf.Predict(x[c.n:])
			} else {
				writeTreeDigest(h, tree.root)
				pred, err = tree.Predict(x[c.n:])
			}
			if err != nil {
				t.Fatal(err)
			}
			write(pred)
			write(h.Sum(nil))
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
