//go:build !goexperiment.simd

package simd

import (
	"math"
	"slices"
	"testing"
)

func TestDefaultF64ActivationOverlap(t *testing.T) {
	input := []float64{-2.25, 1, -3, 5, 0, -0.5, 2, -4, 12}
	for _, op := range []struct {
		name string
		run  func([]float64, []float64)
		elem func(float64) float64
	}{
		{
			name: "scaled exp",
			run:  func(dst, src []float64) { ExpScaledF64(dst, src, -0.5) },
			elem: func(x float64) float64 { return math.Exp(-0.5 * x) },
		},
		{
			name: "sigmoid",
			run:  SigmoidF64,
			elem: func(x float64) float64 {
				if x >= 0 {
					return 1 / (1 + math.Exp(-x))
				}
				z := math.Exp(x)
				return z / (1 + z)
			},
		},
	} {
		t.Run(op.name, func(t *testing.T) {
			for _, shift := range []int{0, 1} {
				got, want := slices.Clone(input), slices.Clone(input)
				n := len(input) - shift
				for i := range n {
					want[i+shift] = op.elem(want[i])
				}
				op.run(got[shift:], got[:n])
				for i, value := range got {
					if math.Float64bits(value) != math.Float64bits(want[i]) {
						t.Fatalf("shift %d, index %d = %016x, want %016x", shift, i, math.Float64bits(value), math.Float64bits(want[i]))
					}
				}
			}
		})
	}
}

func TestDefaultF64SigmoidMixedLanes(t *testing.T) {
	src := []float64{-2.25, 1, -3, 5, math.Copysign(0, -1), 0x1p-29, -0x1p-29, -700, 701, -745, math.Inf(1), math.Inf(-1), math.Float64frombits(0x7ff8000000000034), -2}
	got := make([]float64, len(src))
	SigmoidF64(got, src)
	for i, x := range src {
		var want float64
		if x >= 0 {
			want = 1 / (1 + math.Exp(-x))
		} else {
			z := math.Exp(x)
			want = z / (1 + z)
		}
		if math.Float64bits(got[i]) != math.Float64bits(want) {
			t.Fatalf("sigmoid(%g) = %x, want %x", x, got[i], want)
		}
	}
}
