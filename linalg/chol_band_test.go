package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCholBandMatchesDense(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 5))
	for _, n := range []int{1, 15, 31, 32, 33, 67, 133, 389} {
		for _, band := range []int{0, 1, 3, 7, 13, 16, 19, 32, 33, 63, n - 1} {
			if band >= n {
				continue
			}
			raw := tensor.New(tensor.F64, tensor.Shape{n + 1, n + 1})
			for i := 1; i <= n; i++ {
				raw.SetF64(float64(band+2), i, i)
				for j := max(1, i-band); j < i; j++ {
					v := rng.Float64() - .5
					raw.SetF64(v, i, j)
					raw.SetF64(v, j, i)
				}
			}
			sub, err := raw.Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err := sub.Slice(1, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err = a.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			got, width, err := cholFactor(a, n, true, false)
			if err != nil || width != band {
				t.Fatalf("n=%d band=%d width=%d err=%v", n, band, width, err)
			}
			ref, _, err := cholFactor(a, n, false, true)
			if err != nil {
				t.Fatal(err)
			}
			l, step := cholLayout(got, n)
			for i := range n {
				for j := max(0, i-band); j <= i; j++ {
					if l[i*step+j] != ref.AtF64(i, j) {
						t.Fatalf("n=%d band=%d factor[%d,%d]", n, band, i, j)
					}
				}
			}
			cols := []int{1, 3, 8, 15, 16, 17, 33}[band%7]
			rhs := tensor.New(tensor.F32, tensor.Shape{cols, n})
			for i := range rhs.Storage().F32() {
				rhs.Storage().F32()[i] = rng.Float32() - .5
			}
			b, err := rhs.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			x, err := CholSolve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			want, err := cholSolve(a, b, n, true)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(x.Storage().F64(), want.Storage().F64()) {
				t.Fatalf("n=%d band=%d cols=%d solve mismatch", n, band, cols)
			}
		}
	}
}

func TestCholBandValidation(t *testing.T) {
	a := tensor.Eye(tensor.F64, 65)
	a.SetF64(1e-14, 57, 1)
	l, err := Cholesky(a)
	if err != nil || l.AtF64(57, 1) != 1e-14 {
		t.Fatalf("lost small lower entry: %v", err)
	}
	a.SetF64(1, 0, 49)
	if _, err := Cholesky(a); err == nil {
		t.Fatal("accepted asymmetric entry outside band")
	}
	b := tensor.New(tensor.F64, tensor.Shape{65})
	b.SetF64(math.Inf(1), 5)
	x, err := CholSolve(tensor.Eye(tensor.F64, 65), b)
	if err != nil || !math.IsNaN(x.AtF64(6)) {
		t.Fatalf("nonfinite propagation changed: %v", err)
	}
}

func TestCholDotRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 21))
	var x [5][131]float64
	for i := range x {
		for j := range x[i] {
			x[i][j] = rng.NormFloat64()
		}
	}
	for n := range 132 {
		a, b, c, d := cholDotRows(x[0][:], x[1][:], x[2][:], x[3][:], x[4][:], n)
		for i, val := range []float64{a, b, c, d} {
			if val != dot4(x[i][:], x[4][:], n) {
				t.Fatalf("row=%d length=%d", i, n)
			}
		}
	}
}
