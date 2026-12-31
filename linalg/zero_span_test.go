package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestZeroSpan(t *testing.T) {
	for n := 0; n < 150; n++ {
		data := make([]float64, n+2)
		data[0], data[n+1] = 1, 1
		row := data[1 : 1+n]
		if !zeroSpan(row) {
			t.Fatalf("read outside width %d", n)
		}
		for j := range row {
			for _, v := range []float64{math.SmallestNonzeroFloat64, math.Copysign(0, -1), math.NaN(), math.Inf(1), -1} {
				row[j] = v
				if zeroSpan(row) {
					t.Fatalf("n=%d missed %g at %d", n, v, j)
				}
			}
			row[j] = 0
		}
	}
}

func TestCholNarrowDetection(t *testing.T) {
	const n = 521
	raw := tensor.New(tensor.F64, tensor.Shape{n + 1, n + 3})
	sub, err := raw.Slice(0, 1, n+1)
	if err != nil {
		t.Fatal(err)
	}
	a, err := sub.Slice(1, 1, n+1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		a.SetF64(4, i, i)
	}
	a.SetF64(1, 0, 13)
	a.SetF64(1, 13, 0)
	if _, band, err := cholFactor(a, n, true, false); err != nil || band != 13 {
		t.Fatalf("width=%d err=%v", band, err)
	}
	a.SetF64(1e-14, n-1, 5)
	l, band, err := cholFactor(a, n, false, false)
	if err != nil || band != n-6 || l.AtF64(n-1, 5) != 5e-15 {
		t.Fatalf("tiny entry lost, width=%d err=%v", band, err)
	}
	a.SetF64(1, 7, n-2)
	if _, err := Cholesky(a); err == nil {
		t.Fatal("missed asymmetric upper entry")
	}
}

func TestNarrowPanelOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(938, 23))
	for band := 8; band <= 64; band++ {
		n := 137 + band%4
		a := tensor.New(tensor.F64, tensor.Shape{n, n})
		for i := range n {
			a.SetF64(float64(band+2), i, i)
			for j := max(0, i-band); j < i; j++ {
				x := rng.Float64() - .5
				a.SetF64(x, i, j)
				a.SetF64(x, j, i)
			}
		}
		got, err := Cholesky(a)
		if err != nil {
			t.Fatal(err)
		}
		ref, _, err := cholFactor(a, n, false, true)
		if err != nil || !slices.Equal(got.Storage().F64(), ref.Storage().F64()) {
			t.Fatalf("band=%d dense mismatch %v", band, err)
		}
	}
}

func TestCholNonfiniteReplay(t *testing.T) {
	const n = 41
	for _, band := range []int{0, 1, 7, 9, 16} {
		a := tensor.Eye(tensor.F64, n)
		for i := band; i < n && band > 0; i++ {
			a.SetF64(.1, i, i-band)
			a.SetF64(.1, i-band, i)
		}
		for _, cols := range []int{1, 3, 16} {
			b := tensor.New(tensor.F64, tensor.Shape{n, cols})
			for i := range b.Storage().F64() {
				b.Storage().F64()[i] = float64(i % 13)
			}
			b.SetF64(math.Inf(1), 3, 0)
			if cols > 1 {
				b.SetF64(math.NaN(), n-3, 1)
			}
			got, err := CholSolve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			want, err := cholSolve(a, b, n, true)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range got.Storage().F64() {
				w := want.Storage().F64()[i]
				if !(v == w || math.IsNaN(v) && math.IsNaN(w)) {
					t.Fatalf("band=%d cols=%d i=%d got %g want %g", band, cols, i, v, w)
				}
			}
		}
	}
}
