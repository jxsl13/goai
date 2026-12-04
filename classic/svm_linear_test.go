package classic

import (
	"math"
	"slices"
	"testing"
)

func TestSVCLinearTrialUsesFullExpansion(t *testing.T) {
	x := [][]float64{{-2}, {-1}, {1}, {2}}
	y := []float64{-1, -1, 1, 1}
	alpha := []float64{0, .25, .25, 0}
	errors := []float64{0, .5, -.5, 0}
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	kc := newKernelCache(m, x, len(x))
	var s svcLinearTrial
	for _, full := range []bool{true, false} {
		e := slices.Clone(errors)
		if !full {
			e[0], e[3] = 9, -9
		}
		old := slices.Clone(e)
		rho, _, ok := s.finish(kc, alpha, e, y, full, 32)
		if !ok || math.Abs(rho) > m.cfg.tol || math.Abs(s.alpha[1]-.5) > m.cfg.tol || math.Abs(s.alpha[2]-.5) > m.cfg.tol {
			t.Fatalf("full gradient %v: accepted %v, rho %g, alpha %v", full, ok, rho, s.alpha)
		}
		if !slices.Equal(alpha, []float64{0, .25, .25, 0}) || !slices.Equal(e, old) {
			t.Fatal("trial modified the original SMO state")
		}
	}
	// The cached trial errors alone would appear converged at these coefficients.
	copy(s.alpha, alpha)
	clear(s.errors)
	if _, ok := s.certify(kc, y); ok {
		t.Fatal("accepted a model with a violated free margin")
	}
	s.alpha[1] = math.NaN()
	if _, ok := s.certify(kc, y); ok {
		t.Fatal("accepted a nonfinite coefficient")
	}
}

func TestSVCLinearTrialFallsBack(t *testing.T) {
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	x := [][]float64{{-2}, {-1}, {1}, {2}}
	kc := newKernelCache(m, x, len(x))
	y := []float64{-1, -1, 1, 1}
	alpha := []float64{0, .25, .25, 0}
	e := []float64{0, .5, -.5, 0}
	var s svcLinearTrial
	if _, _, ok := s.finish(kc, alpha, e, y, true, 1); ok {
		t.Fatal("accepted before checking the new coefficients")
	}
	if !slices.Equal(alpha, []float64{0, .25, .25, 0}) || !slices.Equal(e, []float64{0, .5, -.5, 0}) {
		t.Fatal("failed trial modified SMO inputs")
	}
	kc.cap = 2
	order := slices.Clone(kc.order)
	if _, _, ok := s.finish(kc, alpha, e, y, false, 32); ok || !slices.Equal(kc.order, order) {
		t.Fatal("trial evicted a working column")
	}
}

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

func TestSVCDotColumnMatchesPredictionKernel(t *testing.T) {
	for _, d := range []int{1, 5, 64} {
		for _, n := range []int{1, 3, 4, 5, 17} {
			rows := make([][]float64, n)
			for i := range rows {
				rows[i] = make([]float64, d)
				for j := range rows[i] {
					rows[i][j] = math.Sin(float64(2*i+j)) * float64(j+1)
				}
			}
			for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly} {
				m := NewSVC(WithSVMKernel(kernel))
				m.gammaVal = .375
				col := newKernelCache(m, rows, n).column(n - 1)
				for i, v := range col {
					if want := m.kernel(rows[n-1], rows[i]); math.Float64bits(v) != math.Float64bits(want) {
						t.Fatalf("%v %dx%d row %d = %g, want %g", kernel, n, d, i, v, want)
					}
				}
			}
		}
	}
}
