package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Unblocked partial pivoting is the arithmetic reference for the panels.
func scalarLU(a *tensor.Tensor) ([]float64, []int, float64) {
	n := a.Shape()[0]
	m := make([]float64, n*n)
	piv := make([]int, n)
	sign := 1.
	for i := range n {
		piv[i] = i
		for j := range n {
			m[i*n+j] = a.AtF64(i, j)
		}
	}
	for k := range n {
		p := k
		for i := k + 1; i < n; i++ {
			if math.Abs(m[i*n+k]) > math.Abs(m[p*n+k]) {
				p = i
			}
		}
		if m[p*n+k] == 0 {
			continue
		}
		if p != k {
			piv[p], piv[k] = piv[k], piv[p]
			sign = -sign
			for j := range n {
				m[p*n+j], m[k*n+j] = m[k*n+j], m[p*n+j]
			}
		}
		for i := k + 1; i < n; i++ {
			m[i*n+k] /= m[k*n+k]
			for j := k + 1; j < n; j++ {
				m[i*n+j] -= m[i*n+k] * m[k*n+j]
			}
		}
	}
	return m, piv, sign
}

func TestLUPanels(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 9))
	for _, n := range []int{1, 15, 16, 17, 31, 32, 33, 65, 129, 161} {
		for _, band := range []int{0, 1, 3, n / 5, n - 1} {
			parent := tensor.New(tensor.F64, tensor.Shape{n + 1, n + 1})
			for i := range n {
				for j := max(0, i-band); j < min(n, i+band+1); j++ {
					parent.SetF64(rng.NormFloat64(), i+1, j+1)
				}
			}
			rows, err := parent.Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err := rows.Slice(1, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := a.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range []*tensor.Tensor{a, tr, tr.Cast(tensor.F32)} {
				f, err := Factor(x)
				if err != nil {
					t.Fatal(err)
				}
				want, piv, sign := scalarLU(x)
				if !slices.Equal(f.lu, want) || !slices.Equal(f.piv, piv) || f.sign != sign {
					t.Fatalf("LU mismatch n=%d band=%d strides=%v dtype=%v", n, band, x.Strides(), x.Dtype())
				}
				if f.first != nil {
					dense := factorLU(x, n, false)
					b := tensor.New(tensor.F64, tensor.Shape{n, 19})
					for i := range b.Storage().F64() {
						b.Storage().F64()[i] = rng.NormFloat64()
					}
					got, err := f.Solve(b)
					if err != nil {
						t.Fatal(err)
					}
					ref, err := dense.Solve(b)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got.Storage().F64(), ref.Storage().F64()) {
						t.Fatalf("band solve n=%d band=%d", n, band)
					}
				}
			}
		}
	}
}

func TestLUSingularPanel(t *testing.T) {
	const n = 137
	a := tensor.New(tensor.F64, tensor.Shape{n, n})
	rng := rand.New(rand.NewPCG(121, 913))
	for i := range a.Storage().F64() {
		if i%n != 13 {
			a.Storage().F64()[i] = rng.NormFloat64()
		}
	}
	f, err := Factor(a)
	if err != nil {
		t.Fatal(err)
	}
	want, piv, sign := scalarLU(a)
	if !slices.Equal(f.lu, want) || !slices.Equal(f.piv, piv) || sign != f.sign || f.Det() != 0 {
		t.Fatal("singular panel differs")
	}
	if _, err := f.Inverse(); err == nil {
		t.Fatal("accepted singular inverse")
	}
}

func TestLUBandNonfinite(t *testing.T) {
	const n = 32
	b := tensor.New(tensor.F64, tensor.Shape{n})
	b.SetF64(math.Inf(1), 5)
	f, err := Factor(tensor.Eye(tensor.F64, n))
	if err != nil {
		t.Fatal(err)
	}
	x, err := f.Solve(b)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(x.AtF64(6)) {
		t.Fatal("zero times infinity must propagate")
	}
}

func TestLUForwardRowGroups(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 15))
	for _, n := range []int{31, 32, 33, 96, 127, 128, 129, 130, 131, 160, 197} {
		a := tensor.New(tensor.F64, tensor.Shape{n, n})
		for i := range a.Storage().F64() {
			a.Storage().F64()[i] = rng.NormFloat64()
		}
		f, err := Factor(a)
		if err != nil {
			t.Fatal(err)
		}
		lu, piv, sign := scalarLU(a)
		if !slices.Equal(f.lu, lu) || !slices.Equal(f.piv, piv) || sign != f.sign {
			t.Fatalf("factor mismatch n=%d", n)
		}
		for _, cols := range []int{1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 19, 32, 35, 65} {
			b := tensor.New(tensor.F64, tensor.Shape{n, cols})
			for i := range b.Storage().F64() {
				b.Storage().F64()[i] = rng.NormFloat64()
			}
			x, err := f.Solve(b)
			if err != nil {
				t.Fatal(err)
			}
			// Independent, ordered scalar substitutions using the original RHS.
			work := make([]float64, n)
			for c := range cols {
				for i, p := range piv {
					v := b.AtF64(p, c)
					for k := 0; k < i; k++ {
						v -= lu[i*n+k] * work[k]
					}
					work[i] = v
				}
				for i := n - 1; i >= 0; i-- {
					v := work[i]
					for k := i + 1; k < n; k++ {
						v -= lu[i*n+k] * work[k]
					}
					work[i] = v / lu[i*n+i]
					if math.Float64bits(x.AtF64(i, c)) != math.Float64bits(work[i]) {
						t.Fatalf("n=%d cols=%d mismatch at (%d,%d)", n, cols, i, c)
					}
				}
			}
		}
	}
}

func TestLUPackedPivotBoundaries(t *testing.T) {
	const n = 195
	rng := rand.New(rand.NewPCG(39, 112))
	for _, zero := range []int{0, 31, 32, 63, 64, 95, 96, n - 1} {
		a := tensor.New(tensor.F64, tensor.Shape{n, n})
		for k := range a.Storage().F64() {
			if k%n != zero {
				a.Storage().F64()[k] = rng.NormFloat64()
			}
		}
		if zero != 0 {
			// The first of equal-magnitude pivots must win.
			a.SetF64(100, 31, 0)
			a.SetF64(-100, 32, 0)
		}
		f, err := Factor(a)
		if err != nil {
			t.Fatal(err)
		}
		lu, piv, sign := scalarLU(a)
		if !slices.Equal(f.lu, lu) || !slices.Equal(f.piv, piv) || sign != f.sign || f.Det() != 0 {
			t.Fatalf("zero column %d differs", zero)
		}
		if _, err := f.Inverse(); err == nil {
			t.Fatalf("accepted singular column %d", zero)
		}
	}
}

// Exercise every row remainder in the packed update, including swaps
// crossing a pivot group and a zero pivot on either side of its boundary.
func TestLUPackedRemainders(t *testing.T) {
	rng := rand.New(rand.NewPCG(179, 31))
	for n := 128; n < 136; n++ {
		for _, zero := range []int{-1, 7, 8, 15, 16, 23, 24} {
			a := tensor.New(tensor.F64, tensor.Shape{n, n})
			for i := range a.Storage().F64() {
				if i%n != zero {
					a.Storage().F64()[i] = rng.NormFloat64()
				}
			}
			a.SetF64(100, n-1, 0)
			f, err := Factor(a)
			if err != nil {
				t.Fatal(err)
			}
			want, piv, sign := scalarLU(a)
			if !slices.Equal(f.piv, piv) || f.sign != sign {
				t.Fatalf("pivot mismatch n=%d zero=%d", n, zero)
			}
			for i, x := range want {
				if math.Float64bits(x) != math.Float64bits(f.lu[i]) {
					t.Fatalf("n=%d zero=%d entry=%d: got %g want %g", n, zero, i, f.lu[i], x)
				}
			}
		}
	}
}
