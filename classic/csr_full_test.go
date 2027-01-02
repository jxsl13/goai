package classic

import (
	"math"
	"slices"
	"testing"
)

func fullTestCSR(n, d int) CSR {
	x := CSR{Cols: d, RowPtr: make([]int, n+1), ColInd: make([]int, n*d), Values: make([]float64, n*d)}
	for i := range x.RowPtr {
		x.RowPtr[i] = i * d
	}
	for i := range x.Values {
		x.ColInd[i] = i % d
		x.Values[i] = float64(i%13 - 6)
	}
	return x
}

func TestCSRFullValidation(t *testing.T) {
	for _, d := range []int{1, 7, 8, 9, 16, 24, 128} {
		x := fullTestCSR(3, d)
		x.Values[0], x.Values[1] = -math.MaxFloat64, math.SmallestNonzeroFloat64
		if width, err := x.validate(); err != nil || width != d {
			t.Fatalf("width=%d want %d, err=%v", width, d, err)
		}
		for i, v := range x.Values {
			for _, bad := range []float64{math.Inf(-1), math.Inf(1), math.NaN(), math.Float64frombits(0xfff0000000000001)} {
				x.Values[i] = bad
				if _, err := x.validate(); err == nil {
					t.Fatalf("accepted nonfinite value at %d, width %d", i, d)
				}
			}
			x.Values[i] = v
			x.ColInd[i] ^= 1
			if _, err := x.validate(); err == nil {
				t.Fatalf("accepted bad column at %d, width %d", i, d)
			}
			x.ColInd[i] ^= 1
		}
		x.RowPtr[1]--
		if _, err := x.validate(); err == nil {
			t.Fatalf("accepted uneven full rows, width %d", d)
		}
	}
}

func TestGMMCSRFullRows(t *testing.T) {
	for _, d := range []int{1, 7, 8, 24, 129} {
		x := fullTestCSR(19, d)
		original := slices.Clone(x.Values)
		rows := make([][]float64, 19)
		for i := range rows {
			rows[i] = original[i*d:][:d:d]
		}
		m, ref := NewGaussianMixture(), NewGaussianMixture()
		if err := m.FitCSR(x); err != nil {
			t.Fatal(err)
		}
		if err := ref.Fit(rows); err != nil {
			t.Fatal(err)
		}
		checkMixtureValues(t, m.Means[0], ref.Means[0])
		checkMixtureValues(t, m.cov[0], ref.cov[0])
		scores, want := make([]float64, 19), make([]float64, 19)
		if err := ref.EvaluateInto(want, nil, nil, rows); err != nil {
			t.Fatal(err)
		}
		if err := m.EvaluateCSRInto(scores, nil, nil, x); err != nil {
			t.Fatal(err)
		}
		checkMixtureValues(t, scores, want)
		if !slices.Equal(original, x.Values) {
			t.Fatal("input modified")
		}
		x.Values[0] = math.MaxFloat64
		if m.FitCSR(x) == nil {
			t.Fatal("accepted infinite variance")
		}
		checkMixtureValues(t, m.Means[0], ref.Means[0])
		x.Values[0] = math.Inf(-1)
		scores[0] = 123
		if m.EvaluateCSRInto(scores, nil, nil, x) == nil || scores[0] != 123 {
			t.Fatal("invalid input published scores")
		}
	}
	m := NewGaussianMixture(WithGMMRegCovar(math.SmallestNonzeroFloat64))
	if m.FitCSR(fullTestCSR(1, 8)) == nil {
		t.Fatal("accepted infinite precision")
	}
}
