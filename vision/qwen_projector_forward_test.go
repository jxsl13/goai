package vision

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/mmproj"
)

func TestQwenVisionGELU(t *testing.T) {
	// Cover several complete chunks and a partial final chunk.
	values := make([]float32, 32771)
	for i := range values {
		values[i] = float32(i%257-128) / 16
	}
	mmproj.GELU(values, false)
	for i, got := range values {
		x := float64(i%257-128) / 16
		want := float32(0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x))))
		if !(math.Abs(float64(got-want)) <= 1e-7) {
			t.Fatalf("GELU(%g) at %d = %g, want %g", x, i, got, want)
		}
	}
}
