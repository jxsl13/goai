package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
)

func TestGBMPairOrdered(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	for _, shape := range [][2]int{{512, 8}, {513, 17}, {1025, 129}, {2048, 64}} {
		n, d := shape[0], shape[1]
		x := gmmRows(n, d)
		y := make([]float64, n)
		for i, row := range x {
			for j := range row {
				row[j] = float64(j-10) + .25
				if rng.IntN(2) == 0 {
					row[j] += 1.75
				}
			}
			row[1] = row[0]
			row[2] = 0
			row[3] = 1
			if i == n-1 {
				row[3] = 0
			}
		}
		for _, depth := range []int{1, 3, 7} {
			cfg := defaultGBMConfig()
			cfg.maxDepth = depth
			cfg.minSamplesLeaf = 1 + depth%3
			got := newPairGrower(cfg, x, n, d)
			if got == nil {
				t.Fatalf("missing pair grower %v", shape)
			}
			want := newGBMBuilder(x, n, d, depth, cfg.minSamplesLeaf)
			master := make([][]int, d)
			for j := range master {
				master[j] = slices.Clone(want.master[j])
			}
			perm := rng.Perm(n)
			for mode, idx := range [][]int{allIndices(n), perm[:31], perm[:n/2], perm, perm[:1], allIndices(n)} {
				for i := range y {
					y[i] = rng.Float64() - .5
					if mode == 2 {
						y[i] = 1e10 + y[i]
					}
					if mode == 3 {
						y[i] = float64(rng.IntN(3) - 1)
					}
				}
				got.newton, want.newton = mode%2 == 1, mode%2 == 1
				original := slices.Clone(idx)
				a, b := got.grow(y, idx), want.grow(y, idx)
				if !reflect.DeepEqual(a, b) || !slices.Equal(original, idx) || !slices.Equal(got.contrib, want.contrib) || !reflect.DeepEqual(master, want.master) {
					t.Fatalf("shape=%v depth=%d mode=%d", shape, depth, mode)
				}
			}
		}
	}
}

func TestGBMPairFallback(t *testing.T) {
	const n, d = 512, 16
	x := gmmRows(n, d)
	x[4][3] = 1
	for _, v := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.Copysign(0, -1), 2, .5} {
		x[n-1][3] = v
		if newPairGrower(defaultGBMConfig(), x, n, d) != nil {
			t.Fatalf("accepted %g", v)
		}
	}
	x[n-1][3] = 0
	if newPairGrower(defaultGBMConfig(), x[:n-1], n-1, d) != nil {
		t.Fatal("unstable presort")
	}
}

func TestGBMOrderedGainScreen(t *testing.T) {
	rng := rand.New(rand.NewPCG(111, 987))
	const n, d = 129, 11
	x := gmmRows(n, d)
	for i, r := range x {
		for j := range r {
			r[j] = float64(rng.IntN(1 + j*8))
		}
		r[0] = float64(i)
		r[d-1] = r[0]
	}
	b := newGBMBuilder(x, n, d, 3, 2)
	b.cols = b.master
	b.y = make([]float64, n)
	for trial := range 250 {
		scale := math.Ldexp(1, []int{-1030, -512, -400, 0, 410, 510, 990}[trial%7])
		base := rng.NormFloat64() * scale
		var total float64
		for i := range b.y {
			v := rng.NormFloat64() * scale
			if trial%2 == 0 {
				v = base + 1e-13*v
			}
			b.y[i] = v
			total += v
		}
		var want gbmSplit
		for j, ids := range b.cols {
			var sum float64
			for left := 1; left <= n-b.minLeaf; left++ {
				sum += b.y[ids[left-1]]
				a, z := x[ids[left-1]][j], x[ids[left]][j]
				if left < b.minLeaf || a == z {
					continue
				}
				diff := sum/float64(left) - (total-sum)/float64(n-left)
				gain := float64(left) * float64(n-left) / n * diff * diff
				if gain > want.gain {
					want = gbmSplit{j, (a + z) / 2, gain}
				}
			}
		}
		if got := b.bestSplit(0, n, total); got != want {
			t.Fatalf("trial %d got %+v want %+v", trial, got, want)
		}
	}
}
