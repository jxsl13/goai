package classic

import (
	"math"
	"math/bits"
	"slices"
	"testing"
)

func TestGaussianNBWideContributors(t *testing.T) {
	const d, k = 1025, 8
	x, y := gmmRows(k*2, d), make([]int, k*2)
	for i, row := range x {
		c := i % k
		y[i] = 3*c - 5
		// Classes 0 and 1 share a marker. Their posterior is a tie.
		row[max(c, 1)] = 1
		if i >= k {
			row[d-1] = .25
		}
	}
	m := NewGaussianNB()
	if err := m.FitCSR(olsCSR(x), y); err != nil {
		t.Fatal(err)
	}
	if m.exclusive == nil || m.exclusive[1] != 0 || m.exclusive[2] != 3 {
		t.Fatal("incorrect class ownership")
	}
	scores := make([]float64, k)
	c, partial := nbSparseDecision(m, []int{1}, []float64{1}, true, scores)
	if c >= 0 || !partial {
		t.Fatal("expected partial replay")
	}
	for i, v := range scores {
		if math.IsInf(v, -1) != (i >= 2) {
			t.Fatalf("class %d score %g", i, v)
		}
	}
	q := gmmRows(129, d)
	for i, row := range q {
		row[2] = 1
		if i%4 == 1 {
			row[2], row[1] = 0, 1
		}
		if i%4 == 2 {
			row[2], row[1] = 0, 1e-10
		}
	}
	for _, n := range []int{1, 2, 7, 15, 16, len(q)} {
		a := olsCSR(q[:n])
		probs, err := m.PredictProbaCSR(a)
		if err != nil {
			t.Fatal(err)
		}
		labels, err := m.PredictCSR(a)
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range q[:n] {
			want := m.jointRow(row)
			nbNormalize(want)
			if !slices.Equal(probs[i], want) || labels[i] != m.jointArgmax(row) {
				t.Fatalf("n=%d row=%d prediction changed", n, i)
			}
		}
	}
}

func TestGaussianNBCSRMaskLimit(t *testing.T) {
	for _, k := range []int{bits.UintSize, bits.UintSize + 1} {
		const d = 128
		a := CSR{Cols: d, RowPtr: []int{0}}
		y := make([]int, k)
		for c := range k {
			y[c] = c
			a.ColInd = append(a.ColInd, c, d-1)
			a.Values = append(a.Values, 1, math.Copysign(0, -1))
			a.RowPtr = append(a.RowPtr, len(a.Values))
		}
		m := NewGaussianNB()
		if err := m.FitCSR(a, y); err != nil {
			t.Fatal(err)
		}
		if m.exclusive == nil || m.exclusive[d-1] != 0 {
			t.Fatal("invalid index")
		}
		for c := range k {
			if m.exclusive[c] != c+1 {
				t.Fatalf("k=%d class %d owner %d", k, c, m.exclusive[c])
			}
		}
	}
}
