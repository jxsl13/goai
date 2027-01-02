package classic

import "testing"

func TestGMMCSRActiveCoverage(t *testing.T) {
	// Both columns have the same rounded mass. Only the second is absent
	// from a contributing row. The last row has zero responsibility.
	x := olsCSR([][]float64{{1e12, 1e12}, {1e12, 0}, {0, 5}})
	m := NewGaussianMixture()
	if err := m.FitCSR(x); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		w, variance float64
	}{
		{1e-20, 1e4 + 1e-6},
		{0, 1e-6},
		{1e-20, 1e4 + 1e-6},
	} {
		if err := m.momentCSR(x, [][]float64{{1}, {tc.w}, {0}}, 0); err != nil {
			t.Fatal(err)
		}
		checkMixtureValues(t, m.cov[0], []float64{1e-6, tc.variance})
	}
}
