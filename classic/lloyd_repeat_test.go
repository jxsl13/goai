package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestLloydRepeatedOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(917, 442))
	for _, unit := range []bool{false, true} {
		x := gmmRows(619, 103)
		for i, row := range x {
			if i >= 47 {
				copy(row, x[rng.IntN(47)])
				continue
			}
			if i == 0 {
				continue
			}
			for range 6 {
				j := rng.IntN(len(row))
				row[j] = 1
				if !unit {
					row[j] = rng.NormFloat64()
				}
			}
		}
		a := olsCSR(x)
		cols, vals := slices.Clone(a.ColInd), slices.Clone(a.Values)
		p := indexedLloyd{csr: &a, unit: unit}
		p.groupCSR()
		if len(p.reps) != 47 || (p.weight != nil) != unit {
			t.Fatalf("unit=%t reps=%d", unit, len(p.reps))
		}
		for _, k := range []int{2, 9, 101} {
			init := copyMatrix(x[:k])
			copy(init[1], init[0])
			for _, steps := range []int{1, 2, 7} {
				want, labels := exhaustiveLloyd(x, init, steps)
				got, ids, err := KMeansCSR(a, init, steps)
				if err != nil || !slices.Equal(ids, labels) || !slices.EqualFunc(got, want, slices.Equal[[]float64]) {
					t.Fatalf("unit=%t k=%d steps=%d CSR differs: %v", unit, k, steps, err)
				}
				dense, classes, err := KMeans(x, init, steps)
				if err != nil || !slices.Equal(classes, labels) || !slices.EqualFunc(dense, want, slices.Equal[[]float64]) {
					t.Fatalf("unit=%t k=%d steps=%d dense differs: %v", unit, k, steps, err)
				}
			}
		}
		if !slices.Equal(cols, a.ColInd) || !slices.Equal(vals, a.Values) {
			t.Fatal("modified input")
		}
	}
}

func TestLloydGroupFallback(t *testing.T) {
	for _, hash := range []func(int) uint64{
		func(int) uint64 { return 1 },
		func(i int) uint64 { return uint64(i) << 20 },
		func(i int) uint64 { return uint64(i) },
	} {
		owner, reps := groupLloyd(1024, hash, func(a, b int) bool { return a == b })
		if owner != nil || reps != nil {
			t.Fatal("unexpected grouping")
		}
	}
}

func TestLloydRepeatedRealSums(t *testing.T) {
	// Equal rows may have widely separated occurrences. Grouping a
	// value's contributions changes the low bits of this ordered sum.
	x := gmmRows(1024, 8)
	for i, row := range x {
		row[0] = []float64{1e16, 1, -1e16, 2}[i%4]
		row[1] = math.Copysign(0, row[0])
	}
	a := olsCSR(x)
	init := gmmRows(2, 8)
	init[1][7] = 1e20
	want, labels := exhaustiveLloyd(x, init, 3)
	got, ids, err := KMeansCSR(a, init, 3)
	if err != nil || !slices.Equal(ids, labels) || !slices.EqualFunc(got, want, slices.Equal[[]float64]) {
		t.Fatal("addition order changed", err)
	}
}
