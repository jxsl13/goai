package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestEigenBlockBoundaries(t *testing.T) {
	const n = 305
	cuts := []int{0, 1, 49, 51, 100, 181, 182, 214, 305}
	a := make([][]float64, n)
	rng := rand.New(rand.NewPCG(923, 882))
	for b, start := range cuts[:len(cuts)-1] {
		for i := start; i < cuts[b+1]; i++ {
			a[i] = make([]float64, i+1)
			for j := start; j <= i; j++ {
				a[i][j] = rng.NormFloat64()
			}
		}
	}
	// Repeated eigenvalues in two singleton blocks.
	a[0][0], a[181][181] = 100, 100
	input := eigenInput{rows: a, n: n}
	if got := input.cuts(); !slices.Equal(got, cuts) {
		t.Fatalf("cuts %v", got)
	}
	all, full := SymEig(a)
	for _, k := range []int{1, 2, 9, 47, 104, n} {
		vals, q := SymEigTop(a, k)
		if !slices.Equal(vals, all[:k]) {
			t.Fatalf("k=%d spectrum differs", k)
		}
		for c, v := range q {
			var norm float64
			for i, x := range v {
				norm += x * x
				var sum float64
				for j, y := range v {
					sum += a[max(i, j)][min(i, j)] * y
				}
				if !(math.Abs(sum-vals[c]*x) < 1e-10) {
					t.Fatalf("k=%d pair %d row %d residual", k, c, i)
				}
			}
			if !(math.Abs(norm-1) < 1e-11) {
				t.Fatalf("k=%d pair %d norm squared %g", k, c, norm)
			}
		}
	}
	if full[0][0] != 1 || full[1][181] != 1 {
		t.Fatal("singleton tie order")
	}
	// A single off-diagonal entry can span every intermediate cut.
	a[n-1][0] = math.SmallestNonzeroFloat64
	if got := input.cuts(); got != nil {
		t.Fatalf("split across nonzero: %v", got)
	}
}
