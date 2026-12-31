package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func TestSoftmaxPredictInto(t *testing.T) {
	rng := rand.New(rand.NewPCG(231, 17))
	for _, d := range []int{7, 8, 17, 64} {
		x := make([][]float64, 67)
		for i := range x {
			x[i] = make([]float64, d)
			for j := range x[i] {
				x[i][j] = rng.NormFloat64()
			}
		}
		for _, k := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 31, 63, 64, 65} {
			m := SoftmaxRegression{W: tensor.New(tensor.F64, tensor.Shape{d, k}), B: tensor.New(tensor.F64, tensor.Shape{k})}
			w, b := m.W.Storage().F64(), m.B.Storage().F64()
			for i := range w {
				w[i] = rng.NormFloat64()
			}
			for c := range b {
				b[c] = rng.NormFloat64()
			}
			dst := make([]float64, len(x)*k+2)
			for _, reference := range []bool{false, true} {
				if reference {
					for j := range d {
						w[j*k+k-1] = 0
					}
				}
				for i := range dst {
					dst[i] = math.NaN()
				}
				if err := m.PredictProbaInto(dst[1:len(dst)-1], x); err != nil {
					t.Fatal(err)
				}
				if !math.IsNaN(dst[0]) || !math.IsNaN(dst[len(dst)-1]) {
					t.Fatal("destination overrun")
				}
				rows, err := m.PredictProba(x)
				if err != nil {
					t.Fatal(err)
				}
				pr := make([]float64, k)
				for i, row := range rows {
					if cap(row) != k || !slices.Equal(row, dst[1+i*k:][:k]) {
						t.Fatalf("destination d=%d k=%d row=%d", d, k, i)
					}
					softmaxLogits(pr, x[i], w)
					high := math.Inf(-1)
					for c := range pr {
						pr[c] += b[c]
						high = max(high, pr[c])
					}
					scale := 1 / simd.ExpSumF64(pr, pr, high)
					for c, v := range row {
						want := pr[c] * scale
						if k <= 64 && v != want || !(math.Abs(v-want) < 1e-12) {
							t.Fatalf("d=%d k=%d reference=%t row=%d class=%d got %g want %g", d, k, reference, i, c, v, want)
						}
					}
				}
			}
		}
	}
}

func TestSoftmaxIntoValidation(t *testing.T) {
	var m SoftmaxRegression
	if m.PredictProbaInto(nil, nil) == nil {
		t.Fatal("unfitted")
	}
	m.W = tensor.New(tensor.F64, tensor.Shape{8, 3})
	m.B = tensor.New(tensor.F64, tensor.Shape{3})
	dst := []float64{1, 2, 3, 4, 5, 6}
	if m.PredictProbaInto(dst, [][]float64{make([]float64, 8), nil}) == nil || m.PredictProbaInto(dst, nil) == nil || m.PredictProbaInto(nil, [][]float64{make([]float64, 8)}) == nil || !slices.Equal(dst, []float64{1, 2, 3, 4, 5, 6}) {
		t.Fatal("invalid destination or input")
	}
	if err := m.PredictProbaInto(nil, nil); err != nil {
		t.Fatal(err)
	}
	x := make([][]float64, 8)
	for i := range x {
		x[i] = make([]float64, 8)
	}
	x[1][0] = math.Inf(1)
	m.W.Storage().F64()[0], m.W.Storage().F64()[1] = -1, -2
	out := make([]float64, 24)
	if err := m.PredictProbaInto(out, x); err != nil {
		t.Fatal(err)
	}
	for _, v := range out[3:6] {
		if !math.IsNaN(v) {
			t.Fatal("zero times infinity omitted")
		}
	}
}

func BenchmarkSoftmaxInto(b *testing.B) {
	for _, tc := range softmaxCases {
		x, y, q := tc.data()
		var m SoftmaxRegression
		if err := m.Fit(x, y, tc.k, 100); err != nil {
			b.Fatal(err)
		}
		dst := make([]float64, len(q)*tc.k)
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if err := m.PredictProbaInto(dst, q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
