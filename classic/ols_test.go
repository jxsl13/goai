package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestOLSGramOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 73))
	for _, d := range []int{0, 1, 3, 7, 15, 16, 19, 32, 63, 96, 99, 128, 255, 256} {
		for _, n := range []int{1, 2, 3, 4, 5, 39, 68} {
			for _, sparse := range []bool{false, true} {
				x, y := make([][]float64, n), make([]float64, n)
				size := d + 2
				stride := (size + 3) &^ 3
				data, want := make([]float64, size*stride), make([]float64, size*stride)
				for r := range n {
					row := make([]float64, size)
					for j := range d {
						if !sparse || rng.IntN(16) == 0 {
							row[j] = rng.NormFloat64()
						}
					}
					row[d], row[d+1] = 1, rng.NormFloat64()
					x[r], y[r] = row[:d:d], row[d+1]
					for i, v := range row {
						for j, w := range row[:min(i+1, d+1)] {
							want[i*stride+j] += v * w
						}
					}
				}
				if !olsLowDensity(x, d) || !sparseOLS(x, y, d, stride, data) {
					olsGram(x, y, d, stride, data)
				}
				for i := range size {
					for j := range min(i+1, d+1) {
						if data[i*stride+j] != want[i*stride+j] {
							t.Fatalf("n=%d d=%d sparse=%t [%d,%d]", n, d, sparse, i, j)
						}
					}
				}
			}
		}
	}
}

func TestOLSBatchOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 45))
	for _, d := range []int{0, 1, 7, 8, 9, 16, 33, 255, 256, 257} {
		m := LinearRegression{Coef: make([]float64, d), Intercept: 1.75}
		for i := range d {
			m.Coef[i] = rng.NormFloat64()
		}
		x := make([][]float64, 1027)
		want := make([]float64, len(x))
		for i := range x {
			row := make([]float64, d)
			sum := m.Intercept
			for j, w := range m.Coef {
				row[j] = rng.NormFloat64()
				sum += w * row[j]
			}
			x[i], want[i] = row, sum
		}
		for _, n := range []int{0, 1, 3, 4, 7, 8, 9, 19, 63, 1027} {
			got, err := m.Predict(x[:n])
			if err != nil || !slices.Equal(got, want[:n]) {
				t.Fatalf("n=%d d=%d err=%v", n, d, err)
			}
		}
		x[1026] = make([]float64, d+1)
		if _, err := m.Predict(x); err == nil {
			t.Fatal("accepted ragged query")
		}
	}
}

func TestOLSSparseFallback(t *testing.T) {
	x := make([][]float64, 12)
	for i := range x {
		x[i] = make([]float64, 16)
		x[i][i] = 1
	}
	y := make([]float64, len(x))
	data := make([]float64, 20*18)
	x[9][3] = math.Inf(1)
	if sparseOLS(x, y, 16, 20, data) {
		t.Fatal("sparse path accepted infinity")
	}
	for _, v := range data {
		if v != 0 {
			t.Fatal("fallback retained partial sums")
		}
	}
}

func TestOLSParallelSparseMasks(t *testing.T) {
	for _, d := range []int{16, 63, 64, 65, 127, 128, 129, 255, 256} {
		tc := olsCase{"masks", 127, d, 1, true}
		x, y, _ := tc.data()
		// Include a completely dense row to exercise every bit in the masks.
		for j := range x[0] {
			x[0][j] = float64(j + 1)
		}
		stride := (d + 5) &^ 3
		got, want := make([]float64, (d+2)*stride), make([]float64, (d+2)*stride)
		if !parallelSparseOLS(x, y, d, stride, got) {
			t.Fatal("finite input rejected")
		}
		olsGram(x, y, d, stride, want)
		for i := range d + 2 {
			for j := range min(i+1, d+1) {
				if got[i*stride+j] != want[i*stride+j] {
					t.Fatalf("d=%d [%d,%d]", d, i, j)
				}
			}
		}
		clear(got)
		y[126] = math.NaN()
		if parallelSparseOLS(x, y, d, stride, got) {
			t.Fatal("accepted NaN target")
		}
		for _, v := range got {
			if v != 0 {
				t.Fatal("failed mask construction wrote partial output")
			}
		}
	}
}
