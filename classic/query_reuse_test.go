package classic

import (
	"math"
	"reflect"
	"slices"
	"sync"
	"testing"
)

func TestCompactQueries(t *testing.T) {
	for _, n := range []int{128, 257, 1025} {
		x := gmmRows(n, 7)
		for i, r := range x {
			// All rows have the same sampled coordinates.
			if i >= n/2 {
				r[1] = float64(i % 13)
			}
			if i == n-2 {
				r[2] = math.Copysign(0, -1)
			}
		}
		b := compactQueries(x)
		if b == nil {
			t.Fatal("missed repeated prefix")
		}
		out := make([]float64, n)
		for i, r := range b.rows {
			out[i] = r[1]
		}
		for i, j := range b.index {
			if j > i || !sameQuery(b.rows[j], x[i]) {
				t.Fatalf("incorrect mapping at %d", i)
			}
		}
		expandPredictions(b, out)
		for i, r := range x {
			if out[i] != r[1] {
				t.Fatal("incorrect expansion")
			}
		}
	}
}

func TestRepeatedQueries(t *testing.T) {
	x, y, z, q := (queryCase{"tails", 257, 17, 521, 13}).data()
	m := NewKNNClassifier(WithKNNWeights(KNNDistance))
	reg := NewKNNRegressor()
	nb := NewGaussianNB()
	cls := make([]int, len(y))
	targets := make([]float64, len(y))
	for i, r := range x {
		cls[i] = int(r[0] * 9)
		targets[i] = float64(y[i])
	}
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	if err := reg.Fit(x, z); err != nil {
		t.Fatal(err)
	}
	if err := nb.Fit(x, cls); err != nil {
		t.Fatal(err)
	}
	prob, err := m.PredictProba(q)
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range q {
		want, err := m.PredictProba([][]float64{row})
		if err != nil || !slices.Equal(prob[i], want[0]) {
			t.Fatalf("knn row %d", i)
		}
	}
	prob[0][0] = 42
	if prob[13][0] == 42 {
		t.Fatal("aliased probabilities")
	}
	checkNBInto(t, nb, q)
	for _, cov := range []GMMCovariance{GMMDiag, GMMFull} {
		mix := NewGaussianMixture(WithGMMComponents(4), WithGMMCovariance(cov), WithGMMMaxIter(3))
		if err := mix.Fit(x); err != nil {
			t.Fatal(err)
		}
		n := len(q)
		want := gmmOutputs{scores: make([]float64, n), probabilities: make([]float64, n*4), labels: make([]int, n)}
		mix.evaluate(q, nil, want)
		got := gmmOutputs{scores: make([]float64, n), probabilities: make([]float64, n*4), labels: make([]int, n)}
		if err := mix.EvaluateInto(got.scores, got.probabilities, got.labels, q); err != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("mixture %v mismatch %v", cov, err)
		}
		rows, err := mix.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		for i, r := range rows {
			if !slices.Equal(r, want.probabilities[4*i:][:4]) {
				t.Fatal("mixture probability mismatch")
			}
		}
		rows[0][0] = 42
		if rows[13][0] == 42 {
			t.Fatal("aliased mixture probabilities")
		}
	}
	for _, kernel := range []SVMKernel{SVMKernelRBF, SVMKernelLinear, SVMKernelPoly} {
		svc := NewSVC(WithSVMKernel(kernel))
		if err := svc.Fit(x, targets); err != nil {
			t.Fatal(err)
		}
		for _, labels := range []bool{false, true} {
			want := make([]float64, len(q))
			svc.scoreQueries(want, q, labels)
			got, err := svc.scores(q, labels)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("svc %v labels=%t err=%v", kernel, labels, err)
			}
		}
	}
	for _, depth := range []int{3, 5} {
		boost := NewGradientBoostingRegressor(WithGBMNEstimators(32), WithGBMMaxDepth(depth))
		if err := boost.Fit(x, z); err != nil {
			t.Fatal(err)
		}
		got, err := boost.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		for i, r := range q {
			want, err := boost.Predict([][]float64{r})
			if err != nil || want[0] != got[i] {
				t.Fatalf("boost depth %d row %d", depth, i)
			}
		}
	}
	want, err := reg.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for j := range 5 {
		wg.Go(func() {
			for range 4 {
				got, err := reg.Predict(q[j:])
				if err != nil || !slices.Equal(got, want[j:]) {
					t.Errorf("concurrent row offset %d", j)
				}
			}
		})
	}
	wg.Wait()
}
