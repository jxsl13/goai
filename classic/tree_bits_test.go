package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestCARTBinaryMatchesSorted(t *testing.T) {
	rng := rand.New(rand.NewPCG(879, 217))
	for _, shape := range [][3]int{{128, 32, 2}, {257, 63, 3}, {513, 65, 8}, {317, 129, 32}, {4096, 64, 2}} {
		n, d, k := shape[0], shape[1], shape[2]
		x, y := gmmRows(n, d), make([]int, n)
		for i, row := range x {
			y[i] = rng.IntN(k)
			for j := range row {
				row[j] = float64(rng.IntN(2))
			}
			// Constant and duplicated columns, including both signs of zero.
			row[1] = row[0]
			row[2] = math.Copysign(0, float64(i%2)-.5)
			row[d-1] = 1
		}
		packed := newCartBits(x, k)
		if packed == nil {
			t.Fatalf("missing binary path %v", shape)
		}
		for _, criterion := range []Criterion{Gini, Entropy} {
			cfg := defaultTreeConfig(false)
			cfg.criterion = criterion
			for _, depth := range []int{0, 1, 7, -1} {
				cfg.maxDepth = depth
				cfg.minSamplesLeaf = 1 + rng.IntN(5)
				cfg.minSamplesSplit = 2 + rng.IntN(6)
				ref := cartBuilder{x: x, yi: y, nClasses: k, cfg: cfg}
				got := ref
				got.binary = packed
				ref.initColumns(n, d)
				if !reflect.DeepEqual(got.buildBits(n, d), ref.build(0, n, 0)) {
					t.Fatalf("tree mismatch %v criterion=%v depth=%d", shape, criterion, depth)
				}
			}
			indices := make([]int, n)
			for i := range indices {
				indices[i] = rng.IntN(n)
			}
			buf := new(gatherBuf)
			rows, classes := buf.take(x, y, indices)
			for _, features := range []int{1, 7, d} {
				cfg.maxFeatures = features
				cfg.minSamplesLeaf = 1
				ref := cartBuilder{x: rows, yi: classes, nClasses: k, cfg: cfg, sample: indices, rng: &lcg{state: 53}}
				got := ref
				got.rng = &lcg{state: 53}
				got.binary = packed
				want, actual := ref.buildForestTree(n, d), got.buildForestTree(n, d)
				if !slices.Equal(want, actual) || ref.rng.state != got.rng.state {
					t.Fatalf("bootstrap mismatch %v criterion=%v features=%d", shape, criterion, features)
				}
			}
		}
	}
}

func TestCARTBinaryFallback(t *testing.T) {
	x := gmmRows(129, 33)
	for _, v := range []float64{math.NaN(), math.Inf(1), -1, 2, math.Nextafter(1, 0)} {
		x[82][32] = v
		if newCartBits(x, 2) != nil {
			t.Fatalf("accepted nonbinary value %v", v)
		}
	}
	x[82][32] = 0
	if newCartBits(x, 65) != nil || newCartBits(x[:127], 2) != nil {
		t.Fatal("unbounded histogram or tiny sample")
	}
}

func TestCARTSparseBootstrap(t *testing.T) {
	const n, d = 1031, 129
	x, y := (bitTreeCase{"sparse", n, d, 5, 32, Entropy}).data()
	x, y = x[:n], y[:n]
	// Make one column denser than typical nodes, to mix both counting
	// paths in a single tree. Repeated draws must carry their multiplicity.
	for i := range x {
		x[i][d-1] = float64(i % 2)
	}
	p := newCartBits(x, 5)
	p.indexSparse(y, d)
	if p.columns == nil {
		t.Fatal("no sparse index")
	}
	sample := make([]int, n)
	rng := rand.New(rand.NewPCG(719, 28))
	for i := range sample {
		sample[i] = rng.IntN(n / 2)
	}
	rows, labels := new(gatherBuf).take(x, y, sample)
	for _, criterion := range []Criterion{Gini, Entropy} {
		for _, features := range []int{4, 13, 64, d} {
			cfg := defaultTreeConfig(false)
			cfg.criterion, cfg.maxFeatures = criterion, features
			ref := cartBuilder{x: rows, yi: labels, nClasses: 5, cfg: cfg, sample: sample, rng: &lcg{state: 97}}
			got := ref
			got.binary, got.rng = p, &lcg{state: 97}
			want, actual := ref.buildForestTree(n, d), got.buildForestTree(n, d)
			if !slices.Equal(want, actual) || ref.rng.state != got.rng.state {
				t.Fatalf("sparse bootstrap criterion=%v features=%d", criterion, features)
			}
		}
	}
}
