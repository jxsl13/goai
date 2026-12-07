//go:build !goexperiment.simd

package simd

import (
	"math"
	"slices"
	"testing"
)

func TestNativeScaledF64ExactSignedPrefix(t *testing.T) {
	input := []float64{math.Copysign(0, -1), 0, 0x1p-29, -0x1p-29, 700, -700}
	for k := -990; k <= 990; k++ {
		x := (float64(k) + 0.5) * math.Ln2
		input = append(input, math.Nextafter(x, math.Inf(-1)), x, math.Nextafter(x, math.Inf(1)))
	}
	input = append(input, 701, -745, math.Inf(1), math.Inf(-1), 0.25)
	for _, scale := range []float64{1, -0.75, 0} {
		got := slices.Clone(input)
		if !TryExpScaledF64Exact(got, got, scale) {
			t.Fatal("expected native scaled exponential")
		}
		for i, x := range input {
			want := math.Exp(scale * x)
			if math.Float64bits(got[i]) != math.Float64bits(want) {
				t.Fatalf("exp(%g * %g) = %x, want %x", scale, x, got[i], want)
			}
		}
	}
}
