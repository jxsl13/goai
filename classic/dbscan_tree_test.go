package classic

import "testing"

func TestDBSCANDenseSharedBorder(t *testing.T) {
	// Each tip reaches the origin and its own duplicate cluster. The
	// origin sees only itself and both tips, so the first seed wins it.
	for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
		for _, d := range []int{1, 2, 3, 9} {
			m := NewDBSCAN(WithDBSCANEps(1), WithDBSCANMetric(metric), WithDBSCANMinSamples(4))
			for _, sign := range []float64{-1, 1} {
				x := make([][]float64, 521)
				for i := range x {
					x[i] = make([]float64, d)
					if i == 0 {
						continue
					}
					v := 2 * sign
					if i <= 2 {
						v = sign
					}
					if i%2 == 0 {
						v = -v
					}
					x[i][0] = v
				}
				labels, err := m.Fit(x)
				if err != nil {
					t.Fatal(err)
				}
				for i, id := range labels {
					want := 0
					if i > 0 && i%2 == 0 {
						want = 1
					}
					if id != want || m.core[i] != (i != 0) {
						t.Fatalf("d=%d metric=%v i=%d label=%d core=%v", d, metric, i, id, m.core[i])
					}
				}
			}
		}
	}
}

func TestDBSCANMissedDenseSample(t *testing.T) {
	// Even positions sampled by the heuristic are isolated. Every odd
	// position belongs to one component, exceeding the sparse band budget.
	x := make([][]float64, 2048)
	for i := range x {
		x[i] = []float64{0, 0, 0}
		if i%2 == 0 {
			x[i][0] = float64(i + 2)
		}
	}
	m := NewDBSCAN(WithDBSCANEps(1))
	if m.denseSample(x, 1) {
		t.Fatal("expected sparse sample")
	}
	labels, err := m.Fit(x)
	if err != nil {
		t.Fatal(err)
	}
	for i, id := range labels {
		if id != i%2-1 || m.core[i] != (i%2 == 1) {
			t.Fatalf("i=%d label=%d core=%v", i, id, m.core[i])
		}
	}
}
