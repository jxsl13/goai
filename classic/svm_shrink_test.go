package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestSVCShrinkEligibility(t *testing.T) {
	sets := make([]svcSMOBlock, 2)
	e := make([]float64, 68)
	// Rows tied at a range endpoint stay eligible. Free rows keep both bits.
	for _, v := range []struct {
		i        int
		status   uint8
		gradient float64
	}{
		{0, svcSMOIUp, 5}, {1, svcSMOIUp, 2}, {2, svcSMOILow, -3}, {3, svcSMOILow, -1},
		{4, svcSMOIUp | svcSMOILow, 8}, {67, svcSMOILow, -4},
	} {
		sets[v.i/64].set(v.i, v.status)
		e[v.i] = v.gradient
	}
	if got := shrinkSMOBlocks(sets, e, -1, 2); got != 3 {
		t.Fatalf("removed %d rows", got)
	}
	if got := svcActiveRows(nil, sets); !slices.Equal(got, []int{1, 3, 4}) {
		t.Fatalf("active rows %v", got)
	}
	if sets[0].up&(1<<4) == 0 || sets[0].low&(1<<4) == 0 {
		t.Fatal("dropped a free row")
	}
}

func TestSVCRestoreInactiveErrors(t *testing.T) {
	x := [][]float64{{-2, .5}, {1, 3}, {-.25, .25}, {4, -1}, {.2, 0}}
	y := []float64{-1, 1, -1, 1, 1}
	alpha := []float64{1, 1, .25, .25, 0}
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	kc := newKernelCache(m, x, len(x))
	sets := make([]svcSMOBlock, 1)
	sets[0].set(1, svcSMOILow)
	sets[0].set(3, svcSMOIUp|svcSMOILow)
	e := []float64{123, 700, 234, 800, 345}
	restoreSMOErrors(kc, sets, alpha, y, e)
	if e[1] != 700 || e[3] != 800 {
		t.Fatal("overwrote an active error")
	}
	for _, i := range []int{0, 2, 4} {
		want := -y[i]
		for j, a := range alpha {
			want += a * y[j] * m.kernel(x[j], x[i])
		}
		if e[i] != want {
			t.Fatalf("error %d = %g, want %g", i, e[i], want)
		}
	}
}

func TestSVCPolynomialPowers(t *testing.T) {
	rng := rand.New(rand.NewPCG(337, 234))
	input := []float64{0, math.Copysign(0, -1), -1, 1, math.Inf(-1), math.Inf(1), math.NaN(), math.SmallestNonzeroFloat64, math.MaxFloat64}
	for _, e := range []int{-341, -340, -1, 0, 1, 340, 341} {
		for i := range 80 {
			z := math.Ldexp(1+rng.Float64(), e)
			if i%2 == 0 {
				z = -z
			}
			input = append(input, z)
		}
	}
	for _, z := range input {
		for _, degree := range []int{-3, 0, 2, 3, 7} {
			got, want := svcPolynomialPower(z, degree), math.Pow(z, float64(degree))
			if math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("(%g)^%d = %g, want %g", z, degree, got, want)
			}
		}
	}
}
