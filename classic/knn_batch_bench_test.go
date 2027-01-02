package classic

import "testing"

func BenchmarkKNNCombined(b *testing.B)      { benchmarkKNNCombined(b, false) }
func BenchmarkKNNCombinedFresh(b *testing.B) { benchmarkKNNCombined(b, true) }

func benchmarkKNNCombined(b *testing.B, fresh bool) {
	for _, tc := range knnBatches {
		b.Run(tc.name, func(b *testing.B) {
			x, y, q := tc.inputs()
			m, _ := tc.models(b, x, y)
			z := olsCSR(q)
			p := make([]float64, tc.q*tc.classes)
			labels := make([]int, tc.q)
			for b.Loop() {
				if fresh {
					p = make([]float64, tc.q*tc.classes)
					labels = make([]int, tc.q)
				}
				var err error
				if tc.csr {
					err = m.EvaluateCSRInto(p, labels, z)
				} else {
					err = m.EvaluateInto(p, labels, q)
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
