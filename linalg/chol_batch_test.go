package linalg_test

import (
	"testing"

	"github.com/jxsl13/goai/linalg"
)

// Include construction and the first call to expose any preparation
// costs hidden by the steady-state reuse benchmark.
func BenchmarkCholBatch(b *testing.B) {
	for _, tc := range []cholCase{
		{"tail", 769, 16, 768}, {"multi", 1024, 32, 1023}, {"large", 1024, 1, 1023},
		{"uneven", 785, 25, 784}, {"wide", 768, 64, 767}, {"dense", 512, 8, 511},
	} {
		a, rhs := tc.data()
		b.Run(tc.name+"/first", func(b *testing.B) {
			for b.Loop() {
				f, err := linalg.FactorCholesky(a)
				if err != nil {
					b.Fatal(err)
				}
				if _, err = f.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/warm", func(b *testing.B) {
			f, err := linalg.FactorCholesky(a)
			if err != nil {
				b.Fatal(err)
			}
			if _, err = f.Solve(rhs); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if _, err = f.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
