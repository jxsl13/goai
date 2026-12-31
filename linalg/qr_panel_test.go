package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQRPanelBoundaries(t *testing.T) {
	rng := rand.New(rand.NewPCG(120, 51))
	for _, n := range []int{1, 4, 8, 15, 16, 17, 20, 24, 25, 31, 32, 33, 65} {
		const m = 103
		raw := tensor.New(tensor.F64, tensor.Shape{n + 1, m})
		for i := range raw.Storage().F64() {
			raw.Storage().F64()[i] = rng.NormFloat64()
		}
		view, err := raw.Slice(0, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		x, err := view.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range []*tensor.Tensor{x, x.Cast(tensor.F32), x.Cast(tensor.F16)} {
			q, r, err := QR(a)
			if err != nil {
				t.Fatal(err)
			}
			wantQ, wantR, _, _ := refQR(a)
			if !slices.Equal(q.Storage().F64(), wantQ) || !slices.Equal(r.Storage().F64(), wantR) {
				t.Fatalf("QR mismatch %v width %d", a.Dtype(), n)
			}
		}
		// With b=A the solution is the identity. Repeat columns to exercise
		// both a larger RHS than A and a partially filled final panel.
		const cols = 51
		rhs := tensor.New(tensor.F64, tensor.Shape{cols, m})
		for i := range m {
			for j := range cols {
				rhs.SetF64(x.AtF64(i, j%n), j, i)
			}
		}
		b, err := rhs.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		sol, err := Lstsq(x, b)
		if err != nil {
			t.Fatal(err)
		}
		for i := range n {
			for j := range cols {
				want := 0.
				if i == j%n {
					want = 1
				}
				if !(math.Abs(sol.AtF64(i, j)-want) < 1e-12) {
					t.Fatalf("width %d solution at %d,%d", n, i, j)
				}
			}
		}
	}
}

func TestQRZeroColumnPanel(t *testing.T) {
	a := tensor.Eye(tensor.F64, 35)
	a.SetF64(0, 16, 16)
	q, r, err := QR(a)
	if err != nil {
		t.Fatal(err)
	}
	wantQ, wantR, _, _ := refQR(a)
	if !slices.Equal(q.Storage().F64(), wantQ) || !slices.Equal(r.Storage().F64(), wantR) {
		t.Fatal("zero column changed QR")
	}
	if _, err := Lstsq(a, tensor.New(tensor.F64, tensor.Shape{35})); err == nil {
		t.Fatal("accepted zero diagonal")
	}
}

// Compare batching to the original column-at-a-time algorithm on
// matrices large enough to activate several parallel panel batches.
func TestQRParallelOrder(t *testing.T) {
	for _, n := range []int{48, 71, 81, 96, 129, 161} {
		m := max(211, 1+(1<<21)/(n*n))
		rng := rand.New(rand.NewPCG(8, 19))
		a := tensor.New(tensor.F64, tensor.Shape{m, n})
		for j := range a.Storage().F64() {
			a.Storage().F64()[j] = rng.NormFloat64()
		}
		for i := range m {
			a.SetF64(0, i, 17)
		}
		wantQ, wantR, _, _ := refQR(a)
		q, r, err := QR(a)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(q.Storage().F64(), wantQ) || !slices.Equal(r.Storage().F64(), wantR) {
			t.Fatalf("m=%d n=%d factors differ", m, n)
		}
	}
}
