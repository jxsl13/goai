package classic

import (
	"math"
	"slices"
	"testing"
)

func TestSVCSmallRBFCacheMirrorsSelectedColumns(t *testing.T) {
	const n, d = 17, 5
	x := make([][]float64, n)
	for i := range x {
		x[i] = make([]float64, d)
		for j := range x[i] {
			x[i][j] = math.Cos(float64(i + j*j))
		}
	}
	order := slices.Clone(x)
	m := NewSVC(WithSVMKernel(SVMKernelRBF))
	m.gammaVal = .6
	kc := newKernelCache(m, x, n)
	if kc.smallRBF == nil {
		t.Fatal("missing small RBF cache")
	}
	seen := map[int][]float64{}
	for _, i := range []int{9, 3, 16, 0, 3, 5, 7, 4, 8, 2, 10, 1, 6, 11, 15, 12, 14, 13, 9} {
		col := kc.column(i)
		for j, v := range col {
			if want := m.kernel(x[i], x[j]); math.Float64bits(v) != math.Float64bits(want) {
				t.Fatalf("K(%d,%d) = %g, want %g", i, j, v, want)
			}
			if old := seen[j]; old != nil && old[i] != v {
				t.Fatalf("asymmetric K(%d,%d)", i, j)
			}
		}
		if old := seen[i]; old != nil && &old[0] != &col[0] {
			t.Fatal("cache hit replaced a column")
		}
		seen[i] = col
		if kc.smallRBF.left != n-len(seen) {
			t.Fatalf("pending rows = %d", kc.smallRBF.left)
		}
	}
	for i := range order {
		if &x[i][0] != &order[i][0] {
			t.Fatal("cache reordered the caller's training rows")
		}
	}
}

func TestSVCSmallRBFTrialChecksExcludedRows(t *testing.T) {
	m := NewSVC(WithSVMKernel(SVMKernelRBF))
	m.gammaVal = 1
	x := [][]float64{{-2}, {-1}, {1}, {2}}
	y := []float64{-1, -1, 1, 1}
	kc := newKernelCache(m, x, len(x))
	alpha := []float64{0, .5, .5, 0}
	errors := []float64{0, 0, 0, 0}
	var trial svcDualTrial
	if _, _, ok := trial.finish(kc, alpha, errors, y, false, 4); ok {
		t.Fatal("accepted incorrect free margins from the provisional errors")
	}
	if !slices.Equal(alpha, []float64{0, .5, .5, 0}) || !slices.Equal(errors, []float64{0, 0, 0, 0}) {
		t.Fatal("rejected trial changed SMO state")
	}
}
