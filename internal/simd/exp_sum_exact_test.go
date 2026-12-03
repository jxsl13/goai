package simd

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestExpSumF64ExactMatchesScalar(t *testing.T) {
	check := func(x []float64, bias float64) {
		t.Helper()
		var want float64
		for _, v := range x {
			want += math.Exp(v - bias)
		}
		got := ExpSumF64Exact(nil, x, bias)
		if math.Float64bits(got) != math.Float64bits(want) && !(math.IsNaN(got) && math.IsNaN(want)) {
			t.Fatalf("len=%d bias=%v sum=%x, scalar=%x; first values %v", len(x), bias, math.Float64bits(got), math.Float64bits(want), x[:min(2, len(x))])
		}
		dst := append([]float64(nil), x...)
		inPlace := ExpSumF64Exact(dst, dst, bias)
		if math.Float64bits(inPlace) != math.Float64bits(got) && !(math.IsNaN(inPlace) && math.IsNaN(got)) {
			t.Fatal("in-place sum differs")
		}
		for i, v := range dst {
			e := math.Exp(x[i] - bias)
			if math.Float64bits(v) != math.Float64bits(e) && !(math.IsNaN(v) && math.IsNaN(e)) {
				t.Fatalf("exp at %d: %x, scalar %x", i, math.Float64bits(v), math.Float64bits(e))
			}
		}
	}
	rng := rand.New(rand.NewPCG(1234, 8675))
	for range 10000 {
		x := -rng.Float64() * 700
		check([]float64{x, x}, 0)
	}
	for _, x := range []float64{0, -0x1p-28, -0x1p-29, -700, -701, -740, 10, math.Inf(-1), math.Inf(1), math.NaN()} {
		check([]float64{x, x}, 0)
	}
	check([]float64{math.Copysign(0, -1), 0, math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64}, 0)
	check([]float64{1, -745, 1, -700.1, -0.75, -710, 710}, 0)

	for k := 0; k < 1000; k++ {
		boundary := -(float64(k) + 0.5) * math.Ln2
		for _, x := range [...]float64{boundary, math.Nextafter(boundary, 0), math.Nextafter(boundary, math.Inf(-1))} {
			check([]float64{x, x}, 0)
		}
	}
	for _, bias := range []float64{math.Inf(-1), math.Inf(1), math.NaN()} {
		check([]float64{-2, 0, 1, math.Inf(1)}, bias)
	}
	values := make([]float64, 8193)
	for i := range values {
		values[i] = rng.NormFloat64()
	}
	for _, n := range []int{0, 1, 2, 3, 7, 32, 513, len(values)} {
		check(values[:n], 8)
	}
}

func TestExpSumF64ExactWritesOnlyDestination(t *testing.T) {
	src := []float64{0.25, -0.125, -800, 0, 0.125}
	original := slices.Clone(src)
	dst := [7]float64{-11, -11, -11, -11, -11, -11, -11}
	var want float64
	for _, v := range src {
		want += math.Exp(v - 0.25)
	}
	got := ExpSumF64Exact(dst[1:6], src, 0.25)
	if !slices.Equal(src, original) {
		t.Fatal("source changed with a separate destination")
	}
	if got != want || dst[0] != -11 || dst[6] != -11 {
		t.Fatalf("sum %g, output %v", got, dst)
	}
	for i, v := range src {
		if dst[1+i] != math.Exp(v-0.25) {
			t.Fatalf("output %d = %g", i, dst[1+i])
		}
	}
}
