package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestSoftmaxSparseMatchesDense(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 48))
	for _, d := range []int{32, 57, 96} {
		x, y := make([][]float64, 701), make([]int, 701)
		for i := range x {
			row := make([]float64, d)
			if i%7 != 0 {
				for j := range row {
					if rng.IntN(24) == 0 {
						row[j] = rng.NormFloat64()
					}
				}
			}
			x[i] = row
		}
		if compressSoftmax(x, d) == nil {
			t.Fatalf("missed sparse d=%d", d)
		}
		for _, k := range []int{1, 2, 3, 5} {
			for i := range y {
				y[i] = i % k
			}
			var got, want SoftmaxRegression
			if err := got.Fit(x, y, k, 4); err != nil {
				t.Fatal(err)
			}
			if err := want.fitNewton(x, y, k, 4, nil); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got.W.Storage().F64(), want.W.Storage().F64()) || !slices.Equal(got.B.Storage().F64(), want.B.Storage().F64()) {
				t.Fatalf("sparse mismatch d=%d k=%d", d, k)
			}
		}
		x[619][7] = math.Inf(1)
		if compressSoftmax(x, d) != nil {
			t.Fatal("nonfinite input compressed")
		}
		for _, row := range x[8:] {
			for i := range row {
				row[i] = 1
			}
		}
		if compressSoftmax(x, d) != nil {
			t.Fatal("dense suffix compressed")
		}
	}
}

func TestSoftmaxSolvePanels(t *testing.T) {
	rng := rand.New(rand.NewPCG(722, 37))
	for _, n := range []int{47, 48, 49, 50, 51, 55, 64, 131, 259} {
		data := make([]float64, n*n)
		h, want := make([][]float64, n), make([][]float64, n)
		b, x, y := make([]float64, n), make([]float64, n), make([]float64, n)
		for i := range n {
			h[i] = data[i*n:][:n]
			b[i] = rng.NormFloat64()
			for j := range h[i] {
				h[i][j] = rng.Float64() - .5
			}
			h[i][i] += float64(n)
			want[i] = slices.Clone(h[i])
		}
		if err := cholSolveTo(want, b, want, y); err != nil {
			t.Fatal(err)
		}
		if err := softmaxSolve(h, b, x); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x, y) {
			t.Fatalf("solve n=%d", n)
		}
		for i := range n {
			if !slices.Equal(h[i][:i+1], want[i][:i+1]) {
				t.Fatalf("factor n=%d row=%d", n, i)
			}
		}
		h[0][0] = -1
		if softmaxSolve(h, b, x) == nil {
			t.Fatal("accepted negative pivot")
		}
	}
}
