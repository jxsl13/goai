package classic

import "testing"

func BenchmarkCSRSVC(b *testing.B) {
	for _, tc := range sparseSVCCases {
		x, y, q, _ := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		m := tc.model()
		if err := m.FitCSR(train, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/scores", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.DecisionFunctionCSR(query); err != nil {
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
	}
}

func TestExportCSRSVC(t *testing.T) {
	exportSparseSVC(t, func(m *SVC, x [][]float64, y []float64, q [][]float64) (int, []float64, []float64, error) {
		steps, err := m.fitCSR(olsCSR(x), y)
		if err != nil {
			return 0, nil, nil, err
		}
		query := olsCSR(q)
		scores, err := m.DecisionFunctionCSR(query)
		if err != nil {
			return 0, nil, nil, err
		}
		labels, err := m.PredictCSR(query)
		return steps, scores, labels, err
	})
}
