package nn

import (
	"math"
	"testing"
)

func TestOrderedGradientSumBits(t *testing.T) {
	grad := make([]float32, 69)
	for i := range grad {
		grad[i] = float32(i*29%113-56) / 17
	}
	for _, initial := range []float64{0, 0x1p54} {
		want := initial
		for _, value := range grad {
			v := float64(value)
			want += v * v
		}
		if got := sumSqOrderedF32(grad, initial); math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("Float32 gradient sum = %x, want %x", got, want)
		}
	}
}

func TestUnscaleGradientsChecksBeforeNarrowing(t *testing.T) {
	g32, g64, out := make([]float32, 69), make([]float64, 69), make([]float32, 69)
	g64[0] = 2 * math.MaxFloat32
	g32[1], g64[1] = math.SmallestNonzeroFloat32, math.SmallestNonzeroFloat64
	g32[2], g64[2] = math.Float32frombits(0x80000000), math.Copysign(0, -1)

	if unscaleGradients(out, g64, 1) || !math.IsInf(float64(out[0]), 1) {
		t.Fatal("narrowing a finite Float64 product must not raise foundInf")
	}
	if math.Float32bits(out[2]) != 0x80000000 {
		t.Fatal("unscaling lost the Float64 input's negative zero")
	}

	if unscaleGradients(out, g32, 1) {
		t.Fatal("unexpected foundInf for finite Float32 values")
	}
	if out[1] != math.SmallestNonzeroFloat32 || math.Float32bits(out[2]) != 0x80000000 {
		t.Fatal("unscaling changed the Float32 subnormal or negative zero")
	}
	g32[0] = float32(math.Inf(-1))
	if !unscaleGradients(out, g32, 1) || !math.IsInf(float64(out[0]), -1) {
		t.Fatal("expected negative infinity and foundInf from a full vector")
	}

	g64[len(g64)-1] = math.Float64frombits(0x7ff8000020000000)
	if !unscaleGradients(out, g64, 1) || !math.IsNaN(float64(out[len(out)-1])) {
		t.Fatal("expected NaN and foundInf from the scalar tail")
	}
}
