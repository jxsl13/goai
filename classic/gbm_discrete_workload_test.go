package classic

import (
	"crypto/sha256"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type discreteGBMCase struct {
	name               string
	n, d, levels, rate int
}

var discreteGBMCases = []discreteGBMCase{
	{"flags", 4096, 64, 2, 2},
	{"odd", 2051, 127, 2, 4},
	{"sparse", 2048, 512, 2, 32},
	{"dense", 2048, 256, 2, 2},
	{"ordinal", 4096, 64, 8, 0},
	{"ternary", 8192, 32, 3, 0},
	{"ratings", 8193, 127, 5, 0},
	{"levels", 4096, 96, 32, 0},
	{"palette", 2048, 128, 64, 0},
	{"bytes", 4096, 64, 256, 0},
	{"continuous", 4096, 64, 0, 0},
}

func (c discreteGBMCase) data() ([][]float64, []int, []float64) {
	rng := rand.New(rand.NewPCG(719, 210))
	x := gmmRows(c.n+512, c.d)
	y := make([]float64, len(x))
	labels := make([]int, len(x))
	for i, r := range x {
		for j := range r {
			switch {
			case c.levels == 0:
				r[j] = rng.NormFloat64()
			case c.rate > 0:
				if rng.IntN(c.rate) == 0 {
					r[j] = 1
				}
			default:
				r[j] = float64(rng.IntN(c.levels))
			}
		}
		v := .15 * rng.NormFloat64()
		for j := 0; j < 12; j += 2 {
			v += (r[j] - r[j+1]) / float64(max(1, c.levels-1))
		}
		y[i] = v
		if v > 0 {
			labels[i] = 1
		}
	}
	return x, labels, y
}

func (c discreteGBMCase) fit(t testing.TB, x [][]float64, labels []int, y []float64, cls, exact bool) (*GradientBoostingClassifier, *GradientBoostingRegressor) {
	opts := []GBMOption{WithGBMHistogram(255), WithGBMNEstimators(24), WithGBMMaxDepth(3), WithGBMSeed(17)}
	if exact {
		opts = opts[1:]
	}
	if cls {
		m := NewGradientBoostingClassifier(append(opts, WithGBMNewtonLeaves())...)
		if err := m.Fit(x[:c.n], labels[:c.n]); err != nil {
			t.Fatal(err)
		}
		return m, nil
	}
	m := NewGradientBoostingRegressor(opts...)
	if err := m.Fit(x[:c.n], y[:c.n]); err != nil {
		t.Fatal(err)
	}
	return nil, m
}

func BenchmarkDiscreteGBM(b *testing.B) { benchmarkDiscreteGBM(b, false) }
func BenchmarkExactGBM(b *testing.B)    { benchmarkDiscreteGBM(b, true) }
func benchmarkDiscreteGBM(b *testing.B, exact bool) {
	for _, c := range discreteGBMCases {
		x, l, y := c.data()
		for _, kind := range []string{"cls", "reg"} {
			b.Run(c.name+"/"+kind, func(b *testing.B) {
				for b.Loop() {
					c.fit(b, x, l, y, kind == "cls", exact)
				}
			})
		}
	}
}

func TestExportDiscreteGBM(t *testing.T) {
	dir := os.Getenv("GOAI_DISCRETE_GBM")
	exact := os.Getenv("GOAI_GBM_EXACT") == "1"
	if dir == "" {
		t.Skip("set GOAI_DISCRETE_GBM for comparisons")
	}
	for _, c := range discreteGBMCases {
		x, l, y := c.data()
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
		for _, r := range x {
			write(r)
		}
		write(y)
		for _, cls := range []bool{true, false} {
			a, b := c.fit(t, x, l, y, cls, exact)
			var trees []*gbmTree
			var loss, pred []float64
			if cls {
				trees, loss = a.trees, a.trainLoss
				pred, err = a.PredictProba(x[c.n:])
			} else {
				trees, loss = b.trees, b.trainLoss
				pred, err = b.Predict(x[c.n:])
			}
			if err != nil {
				t.Fatal(err)
			}
			write(pred)
			h := sha256.New()
			var visit func(*gbmNode)
			visit = func(node *gbmNode) {
				for _, v := range []any{node.leaf, int64(node.feature), node.threshold, node.value} {
					if err := binary.Write(h, binary.LittleEndian, v); err != nil {
						t.Fatal(err)
					}
				}
				if !node.leaf {
					visit(node.left)
					visit(node.right)
				}
			}
			for _, tree := range trees {
				visit(tree.root)
			}
			if err := binary.Write(h, binary.LittleEndian, loss); err != nil {
				t.Fatal(err)
			}
			write(h.Sum(nil))
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
