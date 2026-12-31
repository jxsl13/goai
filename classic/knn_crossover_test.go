package classic

import (
	"fmt"
	"testing"
)

// Compare both exact searches on the same queries regardless of dispatch.
// Keep setup outside the timed loop so this measures fitted prediction.
func BenchmarkKNNCrossover(b *testing.B) {
	for _, n := range []int{4096, 65536} {
		for _, shape := range []string{"uniform", "blobs", "grid"} {
			for _, d := range []int{4, 6, 8, 10, 12, 15} {
				x, y := knnGeometryData(n+128, d, shape)
				train, q := x[:n], x[n:]
				p := buildPackedIndex(train, 1)
				if p == nil {
					continue
				}
				m := NewKNNClassifier()
				if err := m.Fit(train, y[:n]); err != nil {
					b.Fatal(err)
				}
				tree := buildBallTree(train, ballL2)
				p.k = m.cfg.k
				p.fallback = func() *ballTree { return tree }
				name := fmt.Sprintf("n%d/%s/d%d", n, shape, d)
				run := func(b *testing.B) {
					for b.Loop() {
						if _, err := m.Predict(q); err != nil {
							b.Fatal(err)
						}
					}
				}
				m.packed = nil
				m.search = func(q []float64, s *knnScratch) []neighbour { return tree.kNNInto(q, m.cfg.k, &s.h) }
				b.Run(name+"/tree", run)
				m.packed = p
				m.search = p.nearest
				b.Run(name+"/packed", run)
			}
		}
	}
}
