package classic

import (
	"math"
	"runtime"
	"slices"
	"testing"
)

func TestGaussianNBExclusiveReplay(t *testing.T) {
	// Keep enough unresolved rows together to exercise a full tile
	// and a partial tail even on machines with many workers.
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	const k, d = 9, 129
	x, y, q := (nbCase{"topics", 1152, d, k, 128}).sparseData()
	for i, row := range q {
		clear(row)
		c := i % k
		row[c] = 1
		if i%3 == 1 { // no evidence
			clear(row)
		}
		if i%9 == 2 { // competing indicators
			row[(c+1)%k] = 1
		}
	}
	// Leave both the dense and CSR sampling positions unambiguous.
	for i := 0; i < len(q); i += 16 {
		clear(q[i])
		q[i][i%k] = 1
	}
	for _, csr := range []bool{false, true} {
		m := NewGaussianNB()
		var err error
		if csr {
			err = m.FitCSR(olsCSR(x), y)
		} else {
			err = m.Fit(x, y)
		}
		if err != nil {
			t.Fatal(err)
		}
		if m.exclusive == nil || m.exclusive[0] != 1 {
			t.Fatal("missing exclusive class")
		}
		a := olsCSR(q)
		for i, row := range q {
			r := a.row(i)
			got := nbExclusiveWinner(m, r.cols, r.vals)
			if i%16 == 0 && got != i%k {
				t.Fatalf("row %d not certified", i)
			}
			if got >= 0 {
				scores := m.jointRow(row)
				nbNormalize(scores)
				if scores[got] != 1 {
					t.Fatalf("row %d incorrect certification", i)
				}
			}
		}
		for _, n := range []int{16, 51, 64, 127, 128} {
			checkNBInto(t, m, q[:n])
			probs, err := m.PredictProbaCSR(olsCSR(q[:n]))
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q[:n] {
				want := m.jointRow(row)
				nbNormalize(want)
				if !slices.Equal(probs[i], want) {
					t.Fatalf("CSR fit=%t batch=%d row=%d", csr, n, i)
				}
			}
		}
		for _, bad := range []float64{math.Inf(1), math.NaN(), math.MaxFloat64} {
			if nbExclusiveWinner(m, []int{0, 1}, []float64{1, bad}) >= 0 {
				t.Fatal("unsafe bound")
			}
		}
		// A refit with every coordinate active invalidates the shortcut.
		dense, classes, _ := (nbCase{"control", 512, d, k, 1}).sparseData()
		if err := m.Fit(dense, classes); err != nil || m.exclusive != nil {
			t.Fatalf("stale exclusive cache: %v", err)
		}
	}
}

func TestGaussianNBExclusiveZeroMeans(t *testing.T) {
	// An active feature can have a zero class mean. The variance
	// distinguishes these coordinates from unobserved ones.
	const k, d = 8, 128
	x := gmmRows(2*k, d)
	y := make([]int, 2*k)
	for c := range k {
		x[2*c][c], x[2*c+1][c] = -1, 1
		y[2*c], y[2*c+1] = c, c
	}
	q := gmmRows(67, d)
	for i, row := range q {
		if i%2 != 0 {
			row[i%k] = 1
		}
		if i%5 == 1 {
			row[(i+1)%k] = -1
		}
	}
	for _, smoothing := range []float64{1e-12, 1e-6, 1} {
		m := NewGaussianNB(WithNBVarSmoothing(smoothing))
		if err := m.FitCSR(olsCSR(x), y); err != nil {
			t.Fatal(err)
		}
		if m.exclusive == nil || m.exclusive[k-1] != k {
			t.Fatal("missed zero-mean feature")
		}
		// Alternate raw scores and probabilities so packing and gathering
		// reuse buffers containing nonzero entries from preceding calls.
		for pass := range 3 {
			a := olsCSR(q)
			raw, err := m.JointLogLikelihoodCSR(a)
			if err != nil {
				t.Fatal(err)
			}
			probs, err := m.PredictProbaCSR(a)
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q {
				want := m.jointRow(row)
				if !slices.Equal(raw[i], want) {
					t.Fatalf("pass %d row %d scores changed", pass, i)
				}
				nbNormalize(want)
				if !slices.Equal(probs[i], want) {
					t.Fatalf("pass %d row %d posterior changed", pass, i)
				}
			}
		}
	}
}
