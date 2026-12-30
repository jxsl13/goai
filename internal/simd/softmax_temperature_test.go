package simd

import (
	"math"
	"testing"
)

func TestTemperatureSoftmaxExact(t *testing.T) {
	for _, temp := range []float64{0.25, 1, 1.7, 2, 7} {
		for _, n := range []int{1, 2, 3, 7, 32, 513, 8193} {
			x := make([]float32, n)
			wide := make([]float64, n)
			peak := math.Inf(-1)
			for i := range x {
				x[i] = float32(math.Sin(float64(i)*1.234) * 17)
				if i%19 == 11 {
					x[i] = -800
				}
				wide[i] = float64(x[i])
				peak = max(peak, wide[i]/temp)
			}
			want := make([]float64, n)
			var sum float64
			for i, z := range wide {
				want[i] = math.Exp(z/temp - peak)
				sum += want[i]
			}
			f32, f64 := make([]float64, n), make([]float64, n)
			TemperatureSoftmaxExact(f32, x, temp)
			TemperatureSoftmaxExact(f64, wide, temp)
			for i, v := range want {
				if math.Float64bits(f32[i]) != math.Float64bits(v/sum) || math.Float64bits(f64[i]) != math.Float64bits(v/sum) {
					t.Fatalf("temp %g n %d index %d got %g/%g want %g", temp, n, i, f32[i], f64[i], v/sum)
				}
			}
		}
	}
}
