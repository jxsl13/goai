package classic

import "testing"

func BenchmarkCSRNB(b *testing.B) {
	for _, tc := range sparseNBCases {
		x, y, q := tc.sparseData()
		train, query := olsCSR(x), olsCSR(q)
		m := NewGaussianNB()
		if err := m.FitCSR(train, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/labels", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProbaCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportCSRNB(t *testing.T) {
	exportSparseNB(t, func(m *GaussianNB, x [][]float64, y []int, q [][]float64) ([]int, [][]float64, error) {
		if err := m.FitCSR(olsCSR(x), y); err != nil {
			return nil, nil, err
		}
		query := olsCSR(q)
		labels, err := m.PredictCSR(query)
		if err != nil {
			return nil, nil, err
		}
		probs, err := m.PredictProbaCSR(query)
		return labels, probs, err
	})
}
