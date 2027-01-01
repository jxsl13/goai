package classic

import (
	"math"
	"slices"
	"testing"
)

func TestSVCCSRFormats(t *testing.T) {
	for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly, SVMKernelRBF} {
		tc := sparseSVCFixture{"formats", kernel, 283, 131, 7}
		x, y, q, _ := tc.data()
		clear(x[1])
		clear(q[0])
		for j := range q[1] {
			q[1][j] = float64(j) / 100
		}
		a, b := tc.model(), tc.model()
		train, test := olsCSR(x), olsCSR(q)
		if err := a.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if err := b.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		clear(train.Values)
		clear(train.ColInd)
		clear(train.RowPtr)
		if kernel != SVMKernelRBF {
			if !slices.Equal(a.DualCoef(), b.DualCoef()) || a.Intercept() != b.Intercept() {
				t.Fatalf("%v coefficients", kernel)
			}
		}
		got := b.SupportVectors()
		if kernel != SVMKernelRBF && len(got) != len(a.sv) {
			t.Fatal("support count")
		}
		for i, row := range got {
			if kernel != SVMKernelRBF && !slices.Equal(row, a.sv[i]) {
				t.Fatalf("%v row %d", kernel, i)
			}
			clear(row)
		}
		for _, m := range []*SVC{a, b} {
			scores, err := m.DecisionFunctionCSR(test)
			if err != nil {
				t.Fatal(err)
			}
			labels, err := m.PredictCSR(test)
			if err != nil {
				t.Fatal(err)
			}
			dense, err := m.DecisionFunction(q)
			if err != nil {
				t.Fatal(err)
			}
			predicted, err := m.Predict(q)
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q {
				want := a.decision(row)
				label := a.classNeg
				if want >= 0 {
					label = a.classPos
				}
				sameScore := scores[i] == want && dense[i] == want
				if kernel == SVMKernelRBF {
					limit := 2 * m.cfg.tol * (1 + math.Abs(want))
					sameScore = math.Abs(scores[i]-want) <= limit && math.Abs(dense[i]-want) <= limit
				}
				if !sameScore || scores[i] != dense[i] || labels[i] != label || predicted[i] != label {
					t.Fatalf("%v query %d: %g %g want %g", kernel, i, scores[i], dense[i], want)
				}
			}
		}
		if err := b.Fit(x, y); err != nil || len(b.sv) != len(a.sv) {
			t.Fatal("dense refit", err)
		}
	}
}

func TestSVCCSRScale(t *testing.T) {
	tc := sparseSVCFixture{"scale", SVMKernelRBF, 319, 128, 5}
	x, y, q, _ := tc.data()
	a, b := NewSVC(), NewSVC()
	if err := a.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	if err := b.FitCSR(olsCSR(x), y); err != nil {
		t.Fatal(err)
	}
	if math.Abs(a.Gamma()-b.Gamma()) > 1e-10*a.Gamma() {
		t.Fatalf("gamma %g %g", a.Gamma(), b.Gamma())
	}
	pred, err := a.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	got, err := b.PredictCSR(olsCSR(q))
	if err != nil || !slices.Equal(pred, got) {
		t.Fatal("labels", err)
	}
}

func TestSVCCSRWideAndInvalid(t *testing.T) {
	x := CSR{Cols: 1 << 28, RowPtr: []int{0, 1, 2, 3, 4}, ColInd: []int{0, 0, 1 << 27, 1 << 27}, Values: []float64{1, 2, 1, 2}}
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	y := []float64{-1, -1, 1, 1}
	if _, err := m.PredictCSR(x); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, y); err != nil {
		t.Fatal(err)
	}
	got, err := m.PredictCSR(x)
	if err != nil || !slices.Equal(y, got) {
		t.Fatal(got, err)
	}
	x.ColInd[0] = x.Cols
	if err := m.FitCSR(x, y); err == nil {
		t.Fatal("accepted invalid feature")
	}
	if _, err := m.DecisionFunctionCSR(x); err == nil {
		t.Fatal("accepted invalid query")
	}
}

func TestSVCCSRColumnTails(t *testing.T) {
	for _, n := range []int{257, 283, 514} {
		tc := sparseSVCFixture{"tails", SVMKernelRBF, n, 131, 7}
		x, _, _, _ := tc.data()
		compressed := olsCSR(x)
		a, b := tc.model(), tc.model()
		a.nFeat, b.nFeat = tc.d, tc.d
		a.gammaVal, b.gammaVal = .25, .25
		dense := newKernelCache(a, x, n)
		sparse := kernelCacheFor(b, nil, &compressed, n, tc.d)
		for _, i := range []int{0, 17, n - 1} {
			if !slices.Equal(dense.column(i), sparse.column(i)) {
				t.Fatalf("n=%d column=%d changed across layouts", n, i)
			}
		}
		for _, cache := range []*kernelCache{dense, sparse} {
			cache.releasePanels()
			cache.storage.release()
		}
	}
}
