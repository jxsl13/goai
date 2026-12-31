package linalg_test

import (
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

// Reuse one design matrix for two independent least-squares problems.
func ExampleFactorQR() {
	a := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 0, 1, 1, 1, 2})
	f, err := linalg.FactorQR(a)
	if err != nil {
		panic(err)
	}
	for _, y := range [][]float64{{1, 3, 5}, {3, 2, 1}} {
		x, err := f.Solve(tensor.FromFloat64(tensor.Shape{3}, y))
		if err != nil {
			panic(err)
		}
		fmt.Printf("%.1f %.1f\n", x.AtF64(0), x.AtF64(1))
	}
	// Output:
	// 1.0 2.0
	// 3.0 -1.0
}

func TestQRReuse(t *testing.T) {
	for _, tc := range qrCases {
		t.Run(tc.name, func(t *testing.T) {
			a, b := qrData(tc.m, tc.n, tc.c)
			want, err := linalg.Lstsq(a, b)
			if err != nil {
				t.Fatal(err)
			}
			f, err := linalg.FactorQR(a)
			if err != nil {
				t.Fatal(err)
			}
			clear(a.Storage().F64())
			orig := slices.Clone(b.Storage().F64())
			var wg sync.WaitGroup
			for range 3 {
				wg.Go(func() {
					got, err := f.Solve(b)
					if err != nil {
						t.Error(err)
						return
					}
					if !got.Shape().Equal(want.Shape()) || !slices.Equal(got.Storage().F64(), want.Storage().F64()) {
						t.Error("reused solution differs")
					}
					clear(got.Storage().F64())
				})
			}
			wg.Wait()
			if !slices.Equal(orig, b.Storage().F64()) {
				t.Fatal("modified right-hand side")
			}
		})
	}
}

func TestQRReuseErrors(t *testing.T) {
	var zero linalg.QRFactor
	for _, shape := range []tensor.Shape{{2, 3}, {3, 2}, {3}, {0, 1}} {
		if _, err := linalg.FactorQR(tensor.New(tensor.F64, shape)); err == nil {
			t.Fatalf("accepted %v", shape)
		}
	}
	if _, err := zero.Solve(tensor.Eye(tensor.F64, 2)); err == nil {
		t.Fatal("accepted uninitialized factor")
	}
	f, err := linalg.FactorQR(tensor.Eye(tensor.F64, 3))
	if err != nil {
		t.Fatal(err)
	}
	for _, shape := range []tensor.Shape{{2}, {2, 3}, {3, 1, 1}} {
		if _, err := f.Solve(tensor.New(tensor.F64, shape)); err == nil {
			t.Fatalf("accepted rhs %v", shape)
		}
	}
}

func BenchmarkQRReuse(b *testing.B) {
	for _, tc := range qrCases {
		a, rhs := qrData(tc.m, tc.n, tc.c)
		f, err := linalg.FactorQR(a)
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
	}
}

// Solve for both response columns with the same factor.
func ExampleQRFactor() {
	a := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 0, 1, 1, 1, 2})
	f, err := linalg.FactorQR(a)
	if err != nil {
		panic(err)
	}
	b := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 3, 3, 2, 5, 1})
	x, err := f.Solve(b)
	if err != nil {
		panic(err)
	}
	fmt.Printf("slopes %.1f %.1f\n", x.AtF64(1, 0), x.AtF64(1, 1))
	// Output: slopes 2.0 -1.0
}
