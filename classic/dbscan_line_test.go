package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestDBSCANLineGraph(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 17))
	for _, n := range []int{64, 65, 127, 256, 301} {
		values := make([]float64, n)
		x := make([][]float64, n)
		for i := range x {
			values[i] = float64(rng.IntN(81)-40) / 8
			x[i] = values[i : i+1]
		}
		for pass := range 3 {
			if pass == 1 {
				slices.Sort(values)
			}
			if pass == 2 {
				slices.Reverse(values)
			}
			for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
				for _, k := range []int{1, 2, 7, 12, n} {
					for _, eps := range []float64{math.Nextafter(.125, 0), .125, .375} {
						checkDensityGraph(t, x, eps, metric, k)
					}
				}
			}
		}
	}
}

func TestDBSCANLineExtremeScale(t *testing.T) {
	for _, step := range []float64{math.SmallestNonzeroFloat64, 0x1p-535, 1, 0x1p500, math.MaxFloat64 / 32} {
		x := make([][]float64, 256)
		for i := range x {
			v := float64((37*i)%65-32) * step
			if i%4 == 2 || i == len(x)/2 {
				// All range samples collide. The remaining values still need sorting.
				v = 0
			}
			x[i] = []float64{v}
		}
		for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
			checkDensityGraph(t, x, step, metric, 7)
		}
	}
	for _, bad := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		x := make([][]float64, 64)
		for i := range x {
			x[i] = []float64{float64(i)}
		}
		x[32][0] = bad
		if _, ok := lineOrder(x, make([]int, len(x))); ok {
			t.Fatalf("accepted %g", bad)
		}
	}
}
