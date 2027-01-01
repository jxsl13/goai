package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestGBMHistogramSparseParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 711))
	for _, shape := range [][3]int{{512, 64, 32}, {513, 65, 255}, {1025, 128, 64}, {643, 129, 1024}} {
		n, d, nb := shape[0], shape[1], shape[2]
		x, y := gmmRows(n, d), make([]float64, n)
		for i, row := range x {
			for range 4 {
				j := rng.IntN(d-5) + 5
				row[j] = rng.NormFloat64()
				if j%2 == 0 {
					row[j] = math.Round(3 * row[j])
				}
			}
			row[0] = float64(i%7) - 3
			if i%7 == 3 {
				row[0] = math.Copysign(0, -1)
			}
			row[1] = row[0]
			row[2] = float64(i%4 + 1)
			if i%2 == 0 {
				row[3] = math.Copysign(0, -1)
			}
		}
		perm := rng.Perm(n)
		for _, depth := range []int{1, 3, 8} {
			cfg := defaultGBMConfig()
			cfg.histBins = nb
			cfg.maxDepth = depth
			cfg.minSamplesLeaf = 1 + depth%3
			got, ok := newGBMGrower(cfg, x, n, d).(*sparseHistogram)
			if !ok {
				t.Fatalf("missing sparse histogram %v", shape)
			}
			want := newHistBuilder(x, n, d, depth, cfg.minSamplesLeaf, nb)
			for f := range d {
				if !slices.EqualFunc(got.edges[f], want.edges[f], func(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) }) {
					t.Fatalf("shape %v feature %d edges %v want %v", shape, f, got.edges[f], want.edges[f])
				}
			}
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
				got.newton = mode == 1 || mode == 3
				want.newton = got.newton
				original := slices.Clone(idx)
				a, b := got.grow(y, idx), want.grow(y, idx)
				if !reflect.DeepEqual(a, b) || !slices.Equal(original, idx) || !slices.Equal(got.contrib, want.contrib) {
					t.Fatalf("shape %v depth %d mode %d", shape, depth, mode)
				}
			}
		}
	}
}

func TestGBMHistogramSparseDispatch(t *testing.T) {
	const n, d = 513, 128
	cfg := defaultGBMConfig()
	cfg.histBins = 255
	x := gmmRows(n, d)
	x[0][0] = 1
	if _, ok := newGBMGrower(cfg, x, n, d).(*histBuilder); !ok {
		t.Fatal("binary specialization lost")
	}
	x[0][0] = .25
	if _, ok := newGBMGrower(cfg, x, n, d).(*sparseHistogram); !ok {
		t.Fatal("sparse path missed")
	}
	for j := range x[73] {
		x[73][j] = .3
	}
	if _, ok := newGBMGrower(cfg, x, n, d).(*sparseHistogram); ok {
		t.Fatal("accepted dense row")
	}
	clear(x[73])
	x[7][1] = math.Inf(1)
	if _, ok := newGBMGrower(cfg, x, n, d).(*sparseHistogram); ok {
		t.Fatal("accepted nonfinite feature")
	}
}
