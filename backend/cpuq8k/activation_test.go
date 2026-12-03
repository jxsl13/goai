//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"math"
	"testing"
)

func TestActivationRounding(t *testing.T) {
	for _, peak := range []float32{-127, 127} {
		x := make([]float32, 512)
		copy(x, []float32{peak, .5, 1.5, 2.5, -1.5, -2.5})
		got, ok := quantize(x)
		if !ok || len(got) != 2 {
			t.Fatal("failed to quantize two blocks")
		}
		sign := 1
		if peak > 0 {
			sign = -1
		}
		want := []int{-127, 0, 2 * sign, 2 * sign, -2 * sign, -2 * sign}
		for i, v := range want {
			if int(got[0].qs[i]) != v {
				t.Fatalf("peak %g, element %d = %d, want %d", peak, i, got[0].qs[i], v)
			}
		}
		if float32(got[0].scale) != float32(sign) || got[0].sums[0] != -127 || got[1].scale != 0 {
			t.Fatal("wrong signed scale, group sum or zero block")
		}
	}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(-1)), math.SmallestNonzeroFloat32} {
		x := make([]float32, 256)
		x[0] = v
		if _, ok := quantize(x); ok {
			t.Fatalf("represented %v as a finite activation block", v)
		}
	}
}
