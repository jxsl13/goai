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
			rounded := make([]float32, len(values))
			unroundedSum := ExpSumSoftmaxF32(rounded, values, bias)
			var want float64
			for i, value := range values {
				w := math.Exp(float64(value) - bias)
				if math.Float32bits(rounded[i]) != math.Float32bits(float32(w)) && !(math.IsNaN(w) && math.IsNaN(float64(rounded[i]))) {
					t.Fatalf("softmax exponential %d got %v want %v", i, rounded[i], float32(w))
				}
				if math.Float64bits(exp[i]) != math.Float64bits(w) && !(math.IsNaN(exp[i]) && math.IsNaN(w)) {
					t.Fatalf("length %d, bias %g, element %d: got %x, want %x", len(values), bias, i, exp[i], w)
				}
				want += w
			}
			for _, sum := range []float64{got, unroundedSum, ExpSumF32Exact(nil, values, bias)} {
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

func TestExpSumRoundedF32(t *testing.T) {
	row := make([]float32, 1025)
	for i := range row {
		row[i] = float32(i*1237%3001-3000) / 31
	}
	row[0], row[1], row[2] = 0, math.Float32frombits(1<<31), -math.SmallestNonzeroFloat32
	edge := []float32{-1, -2, -700, -750, -math.MaxFloat32, -103, float32(math.Inf(-1)), -0.5, -1000, -104, 0, 4, float32(math.Inf(-1)), float32(math.Inf(1)), float32(math.NaN())}
	same := func(a, b float64) bool {
		return math.Float64bits(a) == math.Float64bits(b) || math.IsNaN(a) && math.IsNaN(b)
	}
	for _, x := range [][]float32{nil, row[:1], row[1:], row, edge} {
		for _, bias := range []float32{0, 0.123456, 12.875} {
			dst := make([]float32, len(x)+2)
			dst[0], dst[len(dst)-1] = 7, 9
			sum := ExpSumRoundedF32(dst[1:len(dst)-1], x, bias)
			var want float64
			for i, v := range x {
				e := float32(math.Exp(float64(v - bias)))
				if !same(float64(dst[1+i]), float64(e)) {
					t.Fatalf("bias %g exponent %d got %g want %g", bias, i, dst[i+1], e)
				}
				want += float64(e)
			}
			if !same(sum, want) || !same(ExpSumRoundedF32(nil, x, bias), want) {
				t.Fatalf("bias %g length %d sum %g want %g", bias, len(x), sum, want)
			}
			if dst[0] != 7 || dst[len(dst)-1] != 9 {
				t.Fatal("destination guard overwritten")
			}
		}
	}
}
