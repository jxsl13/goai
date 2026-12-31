package classic

import (
	"math"
	"testing"
)

func BenchmarkCARTWorkload(b *testing.B) {
	for _, tc := range []struct {
		name    string
		n, d, k int
		quant   bool
	}{
		{"binary", 4000, 20, 2, false}, {"many", 4000, 20, 32, false}, {"quantized", 4000, 20, 10, true},
		{"wide", 8192, 64, 3, false}, {"narrow", 4096, 4, 3, false}, {"tiny", 95, 8, 2, false},
	} {
		x, y, z := synthFitData(tc.n, tc.d, tc.k)
		if tc.quant {
			for _, row := range x {
				for j, v := range row {
					row[j] = math.Round(7 * v)
				}
			}
		}
		for _, criterion := range []Criterion{Gini, Entropy} {
			name := "gini"
			if criterion == Entropy {
				name = "entropy"
			}
			b.Run(tc.name+"/"+name, func(b *testing.B) {
				for b.Loop() {
					if err := NewDecisionTreeClassifier(WithMaxDepth(12), WithCriterion(criterion)).Fit(x, y); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		b.Run(tc.name+"/regress", func(b *testing.B) {
			for b.Loop() {
				if err := NewDecisionTreeRegressor(WithMaxDepth(12)).Fit(x, z); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
