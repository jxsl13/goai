package classic

import (
	"fmt"
	"testing"
)

func BenchmarkSVCShort(b *testing.B) {
	for _, c := range svcFitCases(b) {
		m := NewSVC(c.options(b)...)
		if err := m.Fit(c.X, c.Y); err != nil {
			b.Fatal(err)
		}
		for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 32, 128} {
			if n > len(c.Query) {
				continue
			}
			b.Run(fmt.Sprintf("%s/q%d", c.Name, n), func(b *testing.B) {
				for b.Loop() {
					if _, err := m.DecisionFunction(c.Query[:n]); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
