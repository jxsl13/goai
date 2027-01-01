package classic

import (
	"math"
	"slices"
	"testing"
)

func TestGaussianNBCSRParity(t *testing.T) {
	for _, tc := range []nbCase{{"topics", 393, 97, 5, 129}, {"binarySparse", 257, 256, 2, 33}, {"manySparse", 512, 256, 32, 65}, {"overlap", 1024, 256, 4, 127}, {"soft", 512, 385, 5, 33}, {"topics", 257, 1031, 3, 17}, {"control", 129, 16, 2, 19}} {
		x, y, q := tc.sparseData()
		clear(q[1])
		q[3][0] = math.SmallestNonzeroFloat64
		for j := range q[7] {
			q[7][j] = float64(j) / 100
		}
		a, b := NewGaussianNB(), NewGaussianNB()
		if err := a.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		train := olsCSR(x)
		if err := b.FitCSR(train, y); err != nil {
			t.Fatal(err)
		}
		clear(train.Values)
		for c := range a.classes {
			if !slices.Equal(a.theta[c], b.theta[c]) {
				t.Fatal("means differ")
			}
			for j, v := range a.sigma[c] {
				if !(math.Abs(v-b.sigma[c][j]) <= 1e-12*(1+math.Abs(v))) {
					t.Fatalf("variance %s %d %d", tc.name, c, j)
				}
			}
		}
		for _, m := range []*GaussianNB{a, b} {
			checkNBInto(t, m, q)
			for _, n := range []int{0, 1, 7, 15, 16, len(q)} {
				input := olsCSR(q)
				input.RowPtr = input.RowPtr[:n+1]
				input.Values = input.Values[:input.RowPtr[n]]
				input.ColInd = input.ColInd[:len(input.Values)]
				labels, err := m.PredictCSR(input)
				if err != nil {
					t.Fatal(err)
				}
				scores, err := m.JointLogLikelihoodCSR(input)
				if err != nil {
					t.Fatal(err)
				}
				prob, err := m.PredictProbaCSR(input)
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range q[:n] {
					want := m.jointRow(row)
					if labels[i] != m.jointArgmax(row) || !slices.Equal(scores[i], want) {
						t.Fatalf("score %s row %d", tc.name, i)
					}
					nbNormalize(want)
					if !slices.Equal(prob[i], want) || cap(prob[i]) != tc.k {
						t.Fatalf("probability %s row %d", tc.name, i)
					}
				}
			}
		}
	}
}

func TestGaussianNBCSRCertification(t *testing.T) {
	x, y, q := (nbCase{"topics", 512, 128, 8, 64}).sparseData()
	m := NewGaussianNB()
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	if m.probeSparse(q[0], true) < 0 {
		t.Fatal("missed separated query")
	}
	q[1][0] = math.Inf(1)
	q[2][0] = math.MaxFloat64
	q[3][0] = math.NaN()
	checkNBInto(t, m, q)
	// Identical per-class rows produce a tie and a nonsaturated posterior.
	for i := range x {
		clear(x[i])
		x[i][0] = float64(i / 8)
	}
	if err := m.FitCSR(olsCSR(x), y); err != nil {
		t.Fatal(err)
	}
	if m.probeSparse(q[0], false) >= 0 {
		t.Fatal("accepted uncertain label")
	}
	query := CSR{Cols: 128, RowPtr: []int{0, 0, 1}, ColInd: []int{1}, Values: []float64{math.Copysign(0, -1)}}
	pred, err := m.PredictCSR(query)
	if err != nil || !slices.Equal(pred, []int{-13, -13}) {
		t.Fatal(pred, err)
	}
	prob, err := m.PredictProbaCSR(query)
	if err != nil || prob[0][0] != .125 || !slices.Equal(prob[0], prob[1]) {
		t.Fatal(prob, err)
	}
	query.ColInd[0] = 128
	if _, err := m.PredictCSR(query); err == nil {
		t.Fatal("invalid index")
	}
	if err := m.FitCSR(query, []int{0, 1}); err == nil {
		t.Fatal("invalid fit")
	}
	if _, err := NewGaussianNB().PredictProbaCSR(query); err == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(CSR{Cols: 128, RowPtr: []int{0, 0, 0}}, []int{0, 1}); err == nil {
		t.Fatal("constant input")
	}
}
