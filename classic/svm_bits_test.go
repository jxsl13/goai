package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func binarySVCRows(n, d int) ([][]float64, []float64) {
	rng := rand.New(rand.NewPCG(376, 17))
	x, y := make([][]float64, n), make([]float64, n)
	for i := range x {
		row := make([]float64, d)
		for j := range row {
			row[j] = float64(rng.IntN(2))
		}
		x[i] = row
		y[i] = float64(i % 2)
	}
	return x, y
}

func TestSVCBinaryColumns(t *testing.T) {
	for _, d := range []int{32, 63, 64, 65, 127, 128, 255, 512, 1025, 4096} {
		x, _ := binarySVCRows(517, d)
		clear(x[0])
		for j := range x[1] {
			x[1][j] = 1
		}
		for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly, SVMKernelRBF} {
			m := NewSVC(WithSVMKernel(kernel), WithSVMCoef0(-.5))
			m.gammaVal = .137
			kc := newKernelCache(m, x, len(x))
			if kc.binary == nil || kc.packed != nil {
				t.Fatalf("missing binary cache for %v d=%d", kernel, d)
			}
			want := make([]float64, len(x))
			for _, i := range []int{0, 1, 7, 516} {
				kc.fillColumn(want, x[i])
				got := kc.column(i)
				for j, v := range got {
					if v != want[j] {
						t.Fatalf("kernel %v d=%d at %d,%d = %g want %g", kernel, d, i, j, v, want[j])
					}
				}
				if kc.diag[i] != m.kernel(x[i], x[i]) {
					t.Fatal("diagonal mismatch")
				}
			}
			kc.storage.release()
		}
	}
}

func TestSVCBinaryMixedQueries(t *testing.T) {
	for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly, SVMKernelRBF} {
		x, y := binarySVCRows(521, 65)
		m := NewSVC(WithSVMKernel(kernel), WithSVMC(.05))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if m.binary == nil || len(m.binary.codes) != m.binary.words*len(m.sv) {
			t.Fatal("missing or oversized support index")
		}
		q, _ := binarySVCRows(135, 65)
		for i, row := range q {
			if i%7 < 3 || i == len(q)-1 {
				row[i%65] = .5
			}
		}
		for _, n := range []int{0, 1, 4, 8, 13, len(q)} {
			scores, err := m.DecisionFunction(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			labels, err := m.Predict(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			for i, z := range scores {
				want := m.decision(q[i])
				if math.Float64bits(z) != math.Float64bits(want) || (labels[i] == 1) != (want >= 0) {
					t.Fatalf("kernel %v n=%d row=%d got %g want %g", kernel, n, i, z, want)
				}
			}
		}
		before, _ := m.DecisionFunction(q)
		x[301][63] = .25
		after, _ := m.DecisionFunction(q)
		if !slices.Equal(before, after) {
			t.Fatal("model retained mutable training rows")
		}
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if m.binary != nil {
			t.Fatal("stale binary index after refit")
		}
	}
}
