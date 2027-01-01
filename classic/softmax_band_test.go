package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestSoftmaxBandMatchesFull(t *testing.T) {
	rng := rand.New(rand.NewPCG(92, 43))
	for _, d := range []int{32, 57, 96, 129} {
		for _, width := range []int{1, 5, d / 3, d/3 + 1} {
			x := gmmRows(129, d)
			for i, row := range x {
				if i%7 == 0 {
					continue
				}
				first := i % d
				row[first] = rng.NormFloat64()
				row[min(first+width-1, d-1)] = rng.NormFloat64()
			}
			input := olsCSR(x)
			s := compressSoftmax(x, d)
			if s == nil || (s.bandwidth(d) > 0) != (width <= d/3) {
				t.Fatalf("d=%d width=%d dispatch", d, width)
			}
			for _, k := range []int{1, 2, 3, 5} {
				y := make([]int, len(x))
				for i := range y {
					y[i] = i % k
				}
				var full, csr SoftmaxRegression
				if err := full.fitNewton(x, y, k, 3, nil); err != nil {
					t.Fatal(err)
				}
				if err := csr.FitCSR(input, y, k, 3); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(full.W.Storage().F64(), csr.W.Storage().F64()) || !slices.Equal(full.B.Storage().F64(), csr.B.Storage().F64()) {
					t.Fatalf("d=%d span=%d k=%d changed fit", d, width, k)
				}
				got, err := full.PredictProbaCSR(input)
				if err != nil {
					t.Fatal(err)
				}
				want, err := csr.PredictProba(x)
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range got {
					if len(row) != k || cap(row) != k {
						t.Fatal("probability row shape")
					}
					for j, v := range row {
						if !(math.Abs(v-want[i][j]) < 1e-12) {
							t.Fatalf("d=%d k=%d row=%d", d, k, i)
						}
					}
				}
			}
		}
	}
}

func TestSoftmaxBandDamping(t *testing.T) {
	const d, k, w = 33, 3, 4
	h := softmaxBandRows(d, k, w)
	offsets := make([]int, d+2)
	for a := range d + 1 {
		offsets[a+1] = offsets[a] + min(a+w, d) + 1 - (a &^ 3)
	}
	grams := make([]float64, offsets[d+1]*k*(k+1)/2)
	for i := range h {
		for j := range h[i] {
			h[i][j] = math.NaN()
		}
	}
	b, x := make([]float64, len(h)), make([]float64, len(h))
	for i := range b {
		b[i] = float64(i + 1)
	}
	for _, eps := range []float64{1e-8, 1e-6, 1e-3} {
		softmaxBandHessian(h, grams, offsets, k, w, 1, eps)
		diag := h[0][0]
		if err := softmaxBandSolve(h, b, x, k, w); err != nil {
			t.Fatal(err)
		}
		for i, v := range x {
			if !(math.Abs(v*diag-b[i]) < 1e-10) {
				t.Fatalf("damping=%g i=%d result=%g", eps, i, v)
			}
		}
	}
	h[0][0] = -1
	if softmaxBandSolve(h, b, x, k, w) == nil {
		t.Fatal("nonpositive pivot accepted")
	}
}

func TestSoftmaxCSRValidation(t *testing.T) {
	var m SoftmaxRegression
	valid := CSR{Cols: 2, RowPtr: []int{0, 1, 1, 2}, ColInd: []int{0, 1}, Values: []float64{0, 1}}
	y := []int{0, 1, 0}
	if _, err := m.PredictProbaCSR(valid); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(valid, y, 2, 3); err != nil {
		t.Fatal(err)
	}
	before := m.W
	for _, bad := range [][]int{nil, {1, -1, 0}, {2, 1, 0}} {
		if err := m.FitCSR(valid, bad, 2, 3); err == nil {
			t.Fatal("accepted invalid labels")
		}
	}
	valid.ColInd[1] = 2
	if err := m.FitCSR(valid, y, 2, 3); err == nil || m.W != before {
		t.Fatal("invalid refit")
	}
	if _, err := m.PredictProbaCSR(valid); err == nil {
		t.Fatal("accepted invalid index")
	}
	if _, err := m.PredictProbaCSR(CSR{Cols: 1, RowPtr: []int{0}}); err == nil {
		t.Fatal("wrong width")
	}
}
