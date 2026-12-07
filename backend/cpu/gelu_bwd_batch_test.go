package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestGELUGradientBatchMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 24))
	for _, span := range []float64{2, 24} {
		x, g, got := make([]float64, 259), make([]float64, 259), make([]float64, 259)
		for i := range x {
			x[i], g[i] = span*(rng.Float64()-0.5), 4*(rng.Float64()-0.5)
		}
		x[3] = math.Copysign(0, -1)
		x[4] = math.SmallestNonzeroFloat64
		x[5] = -math.SmallestNonzeroFloat64
		x[6] = math.Nextafter(math.Sqrt(1400), math.Inf(1))
		x[7], x[8] = math.Inf(-1), math.Inf(1)
		x[9] = math.Float64frombits(0x7ff8000000000034)
		geluGradF64Batch(got, x, g)
		for i, value := range got {
			want := geluGradF64(x[i], g[i])
			if math.Float64bits(value) != math.Float64bits(want) {
				t.Fatalf("span %g index %d for x=%x g=%x: got %x want %x", span, i, x[i], g[i], value, want)
			}
		}
	}
}
