package linalg_test

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

func packSPD(a *tensor.Tensor, band int) *tensor.Tensor {
	n := a.Shape()[0]
	ab := tensor.New(tensor.F64, tensor.Shape{band + 1, n})
	for d := 0; d <= band; d++ {
		for j := 0; j+d < n; j++ {
			ab.SetF64(a.AtF64(j+d, j), d, j)
		}
	}
	return ab
}

func ExampleFactorCholeskyBanded() {
	// The diagonal is [4,5,4] and the first subdiagonal is [1,1].
	ab := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{4, 5, 4, 1, 1, 0})
	f, err := linalg.FactorCholeskyBanded(ab)
	if err != nil {
		panic(err)
	}
	for _, v := range [][]float64{{6, 14, 14}, {5, 7, 5}} {
		x, err := f.Solve(tensor.FromFloat64(tensor.Shape{3}, v))
		if err != nil {
			panic(err)
		}
		fmt.Printf("%.2f %.2f %.2f\n", x.AtF64(0), x.AtF64(1), x.AtF64(2))
	}
	// Output:
	// 1.00 2.00 3.00
	// 1.00 1.00 1.00
}

func TestCholReuse(t *testing.T) {
	for _, tc := range cholCases {
		t.Run(tc.name, func(t *testing.T) {
			a, b := tc.data()
			ab := packSPD(a, tc.band)
			if tc.band > 0 {
				ab.SetF64(math.NaN(), 1, tc.n-1)
			} // unused padding
			want, err := linalg.CholSolve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			dense, err := linalg.FactorCholesky(a)
			if err != nil {
				t.Fatal(err)
			}
			packed, err := linalg.FactorCholeskyBanded(ab)
			if err != nil {
				t.Fatal(err)
			}
			clear(ab.Storage().F64())
			clear(a.Storage().F64())
			orig := slices.Clone(b.Storage().F64())
			for _, f := range []*linalg.CholeskyFactor{dense, packed} {
				for range 2 {
					got, err := f.Solve(b)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got.Shape(), b.Shape()) || !slices.Equal(got.Storage().F64(), want.Storage().F64()) {
						t.Fatal("factor reuse mismatch")
					}
					clear(got.Storage().F64())
				}
			}
			if !slices.Equal(b.Storage().F64(), orig) {
				t.Fatal("modified RHS")
			}
		})
	}
}

func TestCholFactorStrides(t *testing.T) {
	const n = 77
	for _, band := range []int{0, 1, 2, 7, 8, 9, 13, 16, 31, 32, 63, 64, 65, 76} {
		a, b := (cholCase{"strided", n, 5, band}).data()
		a = a.Cast(tensor.F32)
		raw := tensor.New(tensor.F32, tensor.Shape{n + 1, band + 1})
		for i := range n {
			for d := 0; d <= band && i+d < n; d++ {
				raw.SetF64(a.AtF64(i+d, i), i+1, d)
			}
		}
		ab, err := raw.Slice(0, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		ab, err = ab.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		f, err := linalg.FactorCholeskyBanded(ab)
		if err != nil {
			t.Fatal(err)
		}
		want, err := linalg.CholSolve(a, b)
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		for range 3 {
			wg.Go(func() {
				got, err := f.Solve(b)
				if err != nil || !slices.Equal(got.Storage().F64(), want.Storage().F64()) {
					t.Errorf("band %d concurrent solve mismatch: %v", band, err)
				}
			})
		}
		wg.Wait()
	}
}

func TestCholFactorErrors(t *testing.T) {
	for _, a := range []*tensor.Tensor{
		tensor.New(tensor.F64, tensor.Shape{3}),
		tensor.New(tensor.F64, tensor.Shape{3, 2}),
		tensor.FromFloat64(tensor.Shape{1, 2}, []float64{1, -1}),
		tensor.FromFloat64(tensor.Shape{1, 2}, []float64{1, math.Inf(1)}),
	} {
		if _, err := linalg.FactorCholeskyBanded(a); err == nil {
			t.Fatalf("accepted %v", a)
		}
	}
	f, err := linalg.FactorCholesky(tensor.Eye(tensor.F64, 4))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Solve(tensor.New(tensor.F64, tensor.Shape{3})); err == nil {
		t.Fatal("accepted wrong RHS")
	}
	if _, err := new(linalg.CholeskyFactor).Solve(tensor.New(tensor.F64, tensor.Shape{3})); err == nil {
		t.Fatal("accepted zero factor")
	}
}

func BenchmarkSPDReuse(b *testing.B) {
	for _, tc := range cholCases {
		a, rhs := tc.data()
		f, err := linalg.FactorCholesky(a)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/reuse", func(b *testing.B) {
			for b.Loop() {
				if _, err := f.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
		if tc.band == tc.n-1 {
			continue
		}
		ab := packSPD(a, tc.band)
		b.Run(tc.name+"/packed", func(b *testing.B) {
			for b.Loop() {
				p, err := linalg.FactorCholeskyBanded(ab)
				if err != nil {
					b.Fatal(err)
				}
				if _, err := p.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func ExampleCholeskyFactor() {
	a := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{4, 2, 2, 3})
	factor, err := linalg.FactorCholesky(a)
	if err != nil {
		panic(err)
	}
	// Solve two systems with the same coefficient matrix.
	for _, rhs := range [][]float64{{8, 8}, {6, 5}} {
		x, err := factor.Solve(tensor.FromFloat64(tensor.Shape{2}, rhs))
		if err != nil {
			panic(err)
		}
		fmt.Printf("%.2f %.2f\n", x.AtF64(0), x.AtF64(1))
	}
	// Output:
	// 1.00 2.00
	// 1.00 1.00
}
