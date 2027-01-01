package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestGBMSparseMatchesPresort(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 711))
	for _, shape := range [][2]int{{512, 64}, {517, 127}, {1025, 256}} {
		n, d := shape[0], shape[1]
		x, y := gmmRows(n, d), make([]float64, n)
		for i, row := range x {
			for range 4 {
				row[rng.IntN(d)] = math.Round(3 * rng.NormFloat64())
			}
			row[0] = float64(i%5 - 2)
			if i%7 == 0 {
				row[0] = math.Copysign(0, -1)
			}
			row[1] = row[0]
			row[2] = float64(i%4 + 1)
			row[3] = math.Copysign(float64(i%3+1), float64(i%2)-.5)
		}
		perm := rng.Perm(n)
		for _, depth := range []int{1, 3, 7} {
			cfg := defaultGBMConfig()
			cfg.maxDepth = depth
			cfg.minSamplesLeaf = 1 + depth%3
			got, ok := newGBMGrower(cfg, x, n, d).(*sparseBoost)
			if !ok {
				t.Fatalf("missing sparse path on %v", shape)
			}
			want := newGBMBuilder(x, n, d, depth, cfg.minSamplesLeaf)
			for mode, idx := range [][]int{allIndices(n), perm[:31], perm[:n/2], perm, perm[:1], allIndices(n), perm[:n-3], allIndices(n), perm[:n/3], perm[:n-1]} {
				for i := range y {
					v := rng.Float64() - .5
					switch mode {
					case 2:
						v += 1e10
					case 3:
						v = float64(rng.IntN(3) - 1)
					case 5:
						v *= 1e125
					case 6:
						v *= 1e-144
					case 7:
						v = 0
					case 8:
						v = .1
					case 9:
						v = x[i][0] + 1e-12*v
					}
					y[i] = v
				}
				got.cfg.newton = mode == 1 || mode == 3
				want.newton = got.cfg.newton
				original := slices.Clone(idx)
				a, b := got.grow(y, idx), want.grow(y, idx)
				if !reflect.DeepEqual(a, b) || !slices.Equal(original, idx) || !slices.Equal(got.contrib, want.contrib) {
					t.Fatalf("shape %v depth %d mode %d", shape, depth, mode)
				}
			}
		}
	}
}

func TestGBMSparseFallback(t *testing.T) {
	const n, d = 513, 128
	cfg := defaultGBMConfig()
	x := gmmRows(n, d)
	x[33][0] = .25
	x[7][1] = math.Inf(1)
	if _, ok := newGBMGrower(cfg, x, n, d).(*sparseBoost); ok {
		t.Fatal("accepted nonfinite feature")
	}
	clear(x[7])
	for j := range x[73] {
		x[73][j] = .3
	}
	if _, ok := newGBMGrower(cfg, x, n, d).(*sparseBoost); ok {
		t.Fatal("accepted dense row")
	}
	clear(x[73])
	cfg.histBins = 16
	if _, ok := newGBMGrower(cfg, x, n, d).(*histBuilder); !ok {
		t.Fatal("histogram option ignored")
	}
}
