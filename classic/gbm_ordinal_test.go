package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestGBMOrdinalMatchesPresort(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 885))
	for _, shape := range [][3]int{{512, 16, 3}, {513, 31, 8}, {1051, 65, 17}, {1024, 64, 256}} {
		n, d, k := shape[0], shape[1], shape[2]
		x, y := gmmRows(n, d), make([]float64, n)
		for _, row := range x {
			for j := range row {
				row[j] = float64(rng.IntN(k) * 255 / (k - 1))
			}
			row[1] = row[0]
			row[2] = 255
		}
		perm := rng.Perm(n)
		for _, depth := range []int{1, 3, 8} {
			cfg := defaultGBMConfig()
			cfg.maxDepth = depth
			cfg.minSamplesLeaf = 1 + depth%3
			got := newOrdinalGrower(cfg, x, n, d)
			if got == nil {
				t.Fatalf("missing ordinal grower %v", shape)
			}
			want := newGBMBuilder(x, n, d, depth, cfg.minSamplesLeaf)
			for mode, idx := range [][]int{allIndices(n), perm[:31], perm[:n/2], perm, perm[:1], allIndices(n), perm[:n-3], allIndices(n)} {
				for i := range y {
					v := rng.Float64() - .5
					switch mode {
					case 2:
						v = 1e10 + v
					case 3:
						v = float64(rng.IntN(3) - 1)
					case 5:
						v *= 1e125
					case 6:
						v *= 1e-144
					case 7:
						v = 0
					}
					y[i] = v
				}
				got.newton, want.newton = mode == 1 || mode == 3, mode == 1 || mode == 3
				original := slices.Clone(idx)
				a, b := got.grow(y, idx), want.grow(y, idx)
				if !reflect.DeepEqual(a, b) || !slices.Equal(original, idx) || !slices.Equal(got.contrib, want.contrib) {
					t.Fatalf("shape=%v depth=%d mode=%d", shape, depth, mode)
				}
			}
		}
	}
}

func TestGBMOrdinalMidpoint(t *testing.T) {
	const n, d = 512, 16
	x, y := gmmRows(n, d), make([]float64, n)
	for i, row := range x {
		row[1] = []float64{0, 10, 255}[i%3]
		row[2] = row[1]
		row[0] = float64(i % 7)
		if row[1] == 255 {
			y[i] = 1
		}
	}
	b := newOrdinalGrower(defaultGBMConfig(), x, n, d)
	root := b.grow(y, allIndices(n)).root
	if root.feature != 1 || root.threshold != 132.5 {
		t.Fatalf("unexpected split %+v", root)
	}
	for _, v := range []float64{math.NaN(), math.Inf(1), -1, math.Copysign(0, -1), 256, math.Nextafter(1, 0)} {
		x[n-1][d-1] = v
		if newOrdinalGrower(defaultGBMConfig(), x, n, d) != nil {
			t.Fatalf("accepted %g", v)
		}
	}
}
