package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestBitRegressionMatchesSorted(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 291))
	for _, shape := range [][3]int{{128, 32, 2}, {257, 63, 3}, {513, 65, 8}, {317, 129, 32}} {
		n, d := shape[0], shape[1]
		x, y := (bitRegressionCase{"test", n, d, shape[2]}).data()
		x, y = x[:n], y[:n]
		indices := make([]int, n)
		for i, r := range x {
			r[1], r[2], r[d-1] = r[0], 0, 1
			indices[i] = rng.IntN(n)
		}
		codes := regressionCodes(x)
		if codes == nil {
			t.Fatal("missing binary path")
		}
		for mode := 0; mode < 4; mode++ {
			for i := range y {
				switch mode {
				case 1:
					y[i] = 1e10 + rng.NormFloat64()
				case 2:
					y[i] = 1e142 * rng.NormFloat64()
				case 3:
					y[i] = float64(rng.IntN(3) - 1)
				}
			}
			cfg := defaultTreeConfig(true)
			cfg.maxDepth = -1
			cfg.minSamplesLeaf = 1 + mode%3
			ref := cartBuilder{x: x, yf: y, regression: true, cfg: cfg}
			got := ref
			got.regBits = newRegressionBits(codes, n, d)
			ref.initColumns(n, d)
			got.initColumns(n, d)
			if !reflect.DeepEqual(got.build(0, n, 0), ref.build(0, n, 0)) {
				t.Fatalf("tree mismatch %v mode=%d", shape, mode)
			}
			rows, targets := new(gatherBuf).takeFloat(x, y, indices)
			for _, features := range []int{1, 7, d} {
				cfg.maxFeatures = features
				ref := cartBuilder{x: rows, yf: targets, regression: true, cfg: cfg, sample: indices, rng: &lcg{state: 53}}
				got := ref
				got.rng = &lcg{state: 53}
				got.regBits = newRegressionBits(codes, n, d)
				want, actual := ref.buildForestTree(n, d), got.buildForestTree(n, d)
				if !slices.Equal(want, actual) || ref.rng.state != got.rng.state {
					t.Fatalf("bootstrap mismatch %v mode=%d features=%d", shape, mode, features)
				}
			}
		}
	}
}

func TestBitRegressionFallback(t *testing.T) {
	x := gmmRows(129, 33)
	for _, v := range []float64{math.NaN(), math.Inf(1), -1, 2, math.Nextafter(1, 0), math.Copysign(0, -1)} {
		x[128][32] = v
		if regressionCodes(x) != nil {
			t.Fatalf("accepted %v", v)
		}
	}
}
