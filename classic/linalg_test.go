package classic

import (
	"math"
	"slices"
	"testing"
)

func TestCholSolvePreservesNewtonInputs(t *testing.T) {
	b := []float64{5, 3}
	a := [][]float64{{4, 1}, {1, 2}}
	x, err := cholSolve(a, b)
	if err != nil || math.Abs(x[0]-1) > 1e-14 || math.Abs(x[1]-1) > 1e-14 {
		t.Fatalf("solution %v, err %v", x, err)
	}
	if !slices.Equal(a[0], []float64{4, 1}) || !slices.Equal(a[1], []float64{1, 2}) || !slices.Equal(b, []float64{5, 3}) {
		t.Fatal("successful solve modified Newton inputs")
	}
	a[1][1] = 0
	if _, err := cholSolve(a, b); err == nil || !slices.Equal(a[1], []float64{1, 0}) || !slices.Equal(b, []float64{5, 3}) {
		t.Fatal("failed solve did not preserve the damped-Newton retry")
	}
}

func TestCholSolveFourColumnsPreserveFactor(t *testing.T) {
	for n := 1; n <= 19; n++ {
		a, want, got := make([][]float64, n), make([][]float64, n), make([][]float64, n)
		b := make([]float64, n)
		for i := range n {
			a[i] = make([]float64, n)
			want[i] = make([]float64, n)
			got[i] = make([]float64, n)
			b[i] = math.Cos(float64(i))
			for j := range i + 1 {
				var v float64
				for k := range n {
					v += math.Sin(float64(1+i*k)) * math.Sin(float64(1+j*k))
				}
				if i == j {
					v += 2
				}
				a[i][j] = v
			}
		}
		for i := range n {
			for j := range i + 1 {
				v := a[i][j]
				for k := range j {
					v -= want[i][k] * want[j][k]
				}
				if i == j {
					want[i][j] = math.Sqrt(v)
				} else {
					want[i][j] = v / want[j][j]
				}
			}
		}
		if err := cholSolveTo(a, b, got, make([]float64, n)); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			if !slices.Equal(want[i], got[i]) {
				t.Fatalf("size %d factor row %d differs from scalar", n, i)
			}
		}
	}
}
