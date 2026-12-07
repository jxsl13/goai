package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestGELUErfMatchesMath(t *testing.T) {
	check := func(x float64) {
		t.Helper()
		got, want := geluErf(x), math.Erf(x)
		if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("erf(%x) = %x, want %x", x, got, want)
		}
	}
	for _, boundary := range []float64{0, math.Copysign(0, -1), 0x1p-28, 0.84375, 1.25, 6} {
		for _, x := range []float64{math.Nextafter(boundary, math.Inf(-1)), boundary, math.Nextafter(boundary, math.Inf(1))} {
			check(x)
			check(-x)
		}
	}
	check(math.Inf(1))
	check(math.Inf(-1))
	check(math.Float64frombits(0x7ff8000000000034))
	rng := rand.New(rand.NewPCG(719, 87))
	for range 20000 {
		check((rng.Float64() - 0.5) * 1.6875)
		check(math.Float64frombits(rng.Uint64()))
	}
}

func TestGELUExactForwardMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 102))
	for _, span := range []float64{2, 24} {
		src64, dst64 := make([]float64, 259), make([]float64, 259)
		src32, dst32 := make([]float32, len(src64)), make([]float32, len(src64))
		for i := range src64 {
			src64[i] = span * (rng.Float64() - 0.5)
		}
		src64[1], src64[2] = math.Inf(1), math.Inf(-1)
		src64[3], src64[4] = math.Copysign(0, -1), math.NaN()
		for i, x := range src64 {
			src32[i] = float32(x)
		}
		geluExactForward(dst64, src64)
		geluExactForward(dst32, src32)
		reference := func(x float64) float64 {
			return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
		}
		for i, x := range src64 {
			if got, want := math.Float64bits(dst64[i]), math.Float64bits(reference(x)); got != want {
				t.Fatalf("float64 element %d with span %g: %016x, want %016x", i, span, got, want)
			}
			if got, want := math.Float32bits(dst32[i]), math.Float32bits(float32(reference(float64(src32[i])))); got != want {
				t.Fatalf("float32 element %d with span %g: %08x, want %08x", i, span, got, want)
			}
		}
	}
}
