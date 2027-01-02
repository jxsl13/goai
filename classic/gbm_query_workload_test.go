package classic

import (
	"fmt"
	"os"
	"testing"
)

func BenchmarkBoostQueryCSR(b *testing.B) {
	for _, hist := range []bool{false, true} {
		kind := "exact"
		if hist {
			kind = "hist"
		}
		for _, tc := range sparseBoostCases {
			x, y, l, q, _, _ := tc.input()
			train, query := regTreeCSR(x), regTreeCSR(q)
			reg, cls := NewGradientBoostingRegressor(tc.opts(hist)...), NewGradientBoostingClassifier(tc.opts(hist)...)
			if err := reg.FitCSR(train, y); err != nil {
				b.Fatal(err)
			}
			if err := cls.FitCSR(train, l); err != nil {
				b.Fatal(err)
			}
			b.Run(kind+"/"+tc.name+"/reg", func(b *testing.B) {
				for b.Loop() {
					if _, err := reg.PredictCSR(query); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(kind+"/"+tc.name+"/cls", func(b *testing.B) {
				for b.Loop() {
					if _, err := cls.PredictProbaCSR(query); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// Spread the same features across a larger address space. Hold
// stored entries per row, model settings and target values fixed.
func BenchmarkBoostQueryWidth(b *testing.B) {
	tc := sparseBoostCases[2]
	x, y, l, q, _, _ := tc.input()
	for _, width := range []int{2049, 16384, 10000000} {
		train, query := spreadBoost(regTreeCSR(x), width), spreadBoost(regTreeCSR(q), width)
		for _, depth := range []int{3, 5} {
			tc.depth = depth
			reg, cls := NewGradientBoostingRegressor(tc.opts(false)...), NewGradientBoostingClassifier(tc.opts(false)...)
			if err := reg.FitCSR(train, y); err != nil {
				b.Fatal(err)
			}
			if err := cls.FitCSR(train, l); err != nil {
				b.Fatal(err)
			}
			name := fmt.Sprintf("%d/depth%d", width, depth)
			b.Run(name+"/reg", func(b *testing.B) {
				for b.Loop() {
					if _, err := reg.PredictCSR(query); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(name+"/cls", func(b *testing.B) {
				for b.Loop() {
					if _, err := cls.PredictProbaCSR(query); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func spreadBoost(a CSR, width int) CSR {
	for i, c := range a.ColInd {
		a.ColInd[i] = c * ((width - 1) / (a.Cols - 1))
	}
	a.Cols = width
	return a
}

// Export the compact equivalent of the depth-five width fixture.
// The Python driver applies the same column expansion as spreadBoost.
func TestExportBoostQueryDeep(t *testing.T) {
	dir := os.Getenv("GOAI_BOOST_SPARSE")
	if dir == "" {
		t.Skip("set GOAI_BOOST_SPARSE for prediction comparisons")
	}
	tc := sparseBoostCases[2]
	tc.depth = 5
	x, y, l, q, z, truth := tc.input()
	train, query := regTreeCSR(x), regTreeCSR(q)
	reg, cls := NewGradientBoostingRegressor(tc.opts(false)...), NewGradientBoostingClassifier(tc.opts(false)...)
	if err := reg.FitCSR(train, y); err != nil {
		t.Fatal(err)
	}
	if err := cls.FitCSR(train, l); err != nil {
		t.Fatal(err)
	}
	pred, err := reg.PredictCSR(query)
	if err != nil {
		t.Fatal(err)
	}
	prob, err := cls.PredictProbaCSR(query)
	if err != nil {
		t.Fatal(err)
	}
	writeBoostExport(t, dir, tc, x, q, y, z, l, truth, pred, prob, reg, cls)
}
