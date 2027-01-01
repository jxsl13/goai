package classic

import (
	"math"
	"slices"
	"testing"
)

func BenchmarkCSRPCA(b *testing.B) {
	for _, tc := range sparsePCACases {
		x := olsCSR(tc.data())
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				var p PCA
				if err := p.FitCSR(x, tc.k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRPCA(t *testing.T) {
	exportSparsePCA(t, func(p *PCA, x [][]float64, k int) error { return p.FitCSR(olsCSR(x), k) })
}

func TestPCASparseBasis(t *testing.T) {
	for _, tc := range []sparsePCACase{
		{"uniform", 513, 64, 18, 64, 4},
		{"mixed", 321, 97, 11, 71, 5},
		{"wide", 65, 513, 10, 513, 7},
		{"weak", 32, 135, 5, 135, 36},
		{"full", 13, 101, 101, 71, 9},
		{"few", 71, 73, 73, 14, 4},
		{"empty", 99, 128, 20, 1, 1},
		{"control", 67, 81, 12, 81, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := tc.data()
			if tc.name != "control" && tc.name != "uniform" {
				for i, row := range x {
					if tc.name == "empty" {
						clear(row)
						continue
					}
					if tc.name == "weak" && i >= 2 {
						copy(row, x[i%2])
						continue
					}
					row[3] = 1e8 + float64(i%5)*.125
					if i%4 != 0 {
						row[7] = 3
					}
					if i%2 == 0 {
						row[1] = 7
					}
				}
			}
			checkPCABasis(t, x, tc.k)
			var p PCA
			csr := olsCSR(x)
			if err := p.FitCSR(csr, tc.k); err != nil {
				t.Fatal(err)
			}
			clear(csr.Values)
			checkFittedPCABasis(t, x, tc.k, &p)
			for j, v := range p.Mean {
				var sum float64
				for _, row := range x {
					sum += row[j]
				}
				if v != sum/float64(tc.n) {
					t.Fatalf("mean %d got %g", j, v)
				}
			}
		})
	}
}

func TestPCACSRValidation(t *testing.T) {
	var p PCA
	x := CSR{Cols: 4, RowPtr: []int{0, 2, 2, 3}, ColInd: []int{1, 2, 1}, Values: []float64{2, math.Copysign(0, -1), -2}}
	if err := p.FitCSR(x, 4); err != nil {
		t.Fatal(err)
	}
	checkFittedPCABasis(t, [][]float64{{0, 2, 0, 0}, {0, 0, 0, 0}, {0, -2, 0, 0}}, 4, &p)
	if !slices.Equal(p.ExplainedVariance, []float64{4, 0, 0, 0}) {
		t.Fatal(p.ExplainedVariance)
	}
	for _, k := range []int{-1, 0, 5} {
		if err := p.FitCSR(x, k); err == nil {
			t.Fatal("accepted invalid k")
		}
	}
	for _, bad := range []CSR{
		{Cols: 4, RowPtr: []int{0, 0}},
		{Cols: math.MaxInt, RowPtr: []int{0, 0, 0}},
		{Cols: 4, RowPtr: []int{0, 2, 2}, ColInd: []int{1, 1}, Values: []float64{2, 3}},
		{Cols: 4, RowPtr: []int{0, 1, 1}, ColInd: []int{3}, Values: []float64{math.Inf(1)}},
	} {
		if err := p.FitCSR(bad, 1); err == nil {
			t.Fatal("accepted invalid CSR")
		}
	}
	if !slices.Equal(p.ExplainedVariance, []float64{4, 0, 0, 0}) {
		t.Fatal("failed refit mutated model")
	}
}
