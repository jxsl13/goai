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

type bitTreeCase struct {
	name                string
	n, d, classes, rate int
	criterion           Criterion
}

var bitTreeCases = []bitTreeCase{
	{"flags", 4096, 64, 2, 2, Gini},
	{"odd", 2051, 127, 7, 4, Entropy},
	{"sparse", 4096, 512, 4, 32, Gini},
	{"wide", 2048, 1024, 8, 64, Entropy},
	{"dense", 4096, 256, 3, 2, Gini},
	{"continuous", 2048, 64, 3, 0, Gini},
}

func (c bitTreeCase) data() ([][]float64, []int) {
	rng := rand.New(rand.NewPCG(719, 107))
	x := gmmRows(c.n+512, c.d)
	y := make([]int, len(x))
	for i, r := range x {
		y[i] = rng.IntN(c.classes)
		for j := range r {
			if c.rate == 0 {
				r[j] = rng.NormFloat64()
			} else if rng.IntN(c.rate) == 0 {
				r[j] = 1
			}
		}
		if rng.IntN(5) != 0 {
			if c.rate == 0 {
				r[y[i]] += 2
			} else {
				r[y[i]] = 1
			}
		}
	}
	return x, y
}
func (c bitTreeCase) fit(t testing.TB, x [][]float64, y []int, forest bool) (*DecisionTreeClassifier, *RandomForestClassifier) {
	if forest {
		m := NewRandomForestClassifier(WithNumTrees(16), WithSeed(38), WithForestCriterion(c.criterion), WithForestMaxDepth(12))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		return nil, m
	}
	m := NewDecisionTreeClassifier(WithCriterion(c.criterion), WithMaxDepth(12))
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	return m, nil
}
func BenchmarkBitTree(b *testing.B) {
	for _, c := range bitTreeCases {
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
func TestExportBitTree(t *testing.T) {
	dir := os.Getenv("GOAI_BIT_TREE_DIR")
	if dir == "" {
		t.Skip("set GOAI_BIT_TREE_DIR for external comparison")
	}
	for _, c := range bitTreeCases {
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
		write([]int64{int64(c.n), int64(c.d), int64(c.criterion)})
		for _, row := range x {
			write(row)
		}
		for _, v := range y {
			write(int32(v))
		}
		for _, forest := range []bool{false, true} {
			tree, rf := c.fit(t, x[:c.n], y[:c.n], forest)
			h := sha256.New()
			var pred []int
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
			for _, v := range pred {
				write(int32(v))
			}
			write(h.Sum(nil))
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
