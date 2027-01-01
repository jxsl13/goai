package classic

import "testing"

func BenchmarkDBSCANCSR(b *testing.B) {
	for _, w := range sparseDensityCases {
		x := olsCSR(w.sparseData())
		b.Run(w.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := w.model().FitCSR(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportDBSCANCSR(t *testing.T) {
	exportDensity(t, sparseDensityCases, densityWorkload.sparseData, func(m *DBSCAN, x [][]float64) ([]int, error) { return m.FitCSR(olsCSR(x)) })
}
