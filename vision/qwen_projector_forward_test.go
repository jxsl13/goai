package vision

import (
	"errors"
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/mmproj"
	"github.com/jxsl13/goai/tensor"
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

func TestQwenProjectionRetriesNonfiniteRows(t *testing.T) {
	failure := errors.New("device failure")
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		for _, invalidPasses := range []int{0, 1, 2} {
			calls := 0
			got, err := finiteQwenProjection(func() (*tensor.Tensor, error) {
				calls++
				value := float32(1.5)
				if calls <= invalidPasses {
					value = bad
				}
				return tensor.WrapFloat32(tensor.Shape{2, 1}, []float32{0, value}), nil
			})
			if calls != min(invalidPasses+1, 2) {
				t.Fatalf("%d invalid passes caused %d forward calls", invalidPasses, calls)
			}
			if invalidPasses == 2 {
				if got != nil || !errors.Is(err, ErrNonfiniteProjection) {
					t.Fatal("persistent nonfinite result escaped")
				}
			} else if err != nil || got.Storage().F32()[1] != 1.5 {
				t.Fatalf("invalid recovered output, error %v", err)
			}
		}
	}
	calls := 0
	_, err := finiteQwenProjection(func() (*tensor.Tensor, error) { calls++; return nil, failure })
	if !errors.Is(err, failure) || calls != 1 {
		t.Fatalf("device failure: %d calls, error %v", calls, err)
	}
}
