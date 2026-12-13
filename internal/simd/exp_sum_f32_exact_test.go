package simd

import (
	"math"
	"testing"
)

func TestExpSumF32Exact(t *testing.T) {
	row := make([]float32, 513)
	for i := range row {
		row[i] = -float32(i*29%1583) / 17
	}
	row[1] = -math.SmallestNonzeroFloat32
	row[2] = float32(math.Copysign(0, -1))
	edge := []float32{-1, -2, -700, -745, -748, 0, float32(math.Inf(-1)), 4, float32(math.Inf(1)), float32(math.NaN())}
	for _, values := range [][]float32{nil, row[:1], row, edge} {
		for _, bias := range []float64{0, 0.125} {
			exp := make([]float64, len(values))
			got := ExpSumF32Exact(exp, values, bias)
			var want float64
			for i, value := range values {
				w := math.Exp(float64(value) - bias)
				if math.Float64bits(exp[i]) != math.Float64bits(w) && !(math.IsNaN(exp[i]) && math.IsNaN(w)) {
					t.Fatalf("length %d, bias %g, element %d: got %x, want %x", len(values), bias, i, exp[i], w)
				}
				want += w
			}
			for _, sum := range []float64{got, ExpSumF32Exact(nil, values, bias)} {
				if math.Float64bits(sum) != math.Float64bits(want) && !(math.IsNaN(sum) && math.IsNaN(want)) {
					t.Fatalf("length %d, bias %g: sum = %x, want %x", len(values), bias, sum, want)
				}
			}
		}
	}
}

func TestExpSumScaledF32Exact(t *testing.T) {
	row := make([]float32, 513)
	for i := range row {
		row[i] = -float32(i*29%1583) / 17
	}
	edge := []float32{-1, -2, -700, -745, 0, float32(math.Inf(-1)), 4, float32(math.Inf(1))}
	for _, values := range [][]float32{nil, row[:1], row, edge} {
		for _, scale := range []float64{0.7, 1.25, 2.5} {
			const bias = 0.125
			var want float64
			for _, value := range values {
				want += math.Exp(float64(value)*scale - bias)
			}
			if got := ExpSumScaledF32Exact(values, scale, bias); math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("length %d and scale %g: sum = %x, want %x", len(values), scale, got, want)
			}
		}
	}
}
