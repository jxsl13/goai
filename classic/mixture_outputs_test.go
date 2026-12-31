package classic

import "testing"

// Benchmark the existing public API for the same three outputs.
func BenchmarkMixtureSeparate(b *testing.B) {
	for _, tc := range mixtureCases {
		x, q := tc.data()
		m := tc.model()
		if err := m.Fit(x); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := m.ScoreSamples(q); err != nil {
					b.Fatal(err)
				}
				if _, err := m.PredictProba(q); err != nil {
					b.Fatal(err)
				}
				if _, err := m.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
