package nlp

import (
	"math/rand/v2"
	"testing"
)

func BenchmarkLookupLongHistory(b *testing.B) {
	for _, tc := range []struct {
		name string
		size int
	}{{"miss", 0}, {"bigram", 2}, {"copy", 8}} {
		b.Run(tc.name, func(b *testing.B) {
			rng := rand.New(rand.NewPCG(123, 1))
			seq := make([]int, 131072)
			for i := range seq {
				seq[i] = rng.IntN(32000)
			}
			seq[len(seq)-1] = 40000
			copy(seq[65536:], seq[len(seq)-tc.size:])
			b.ReportAllocs()
			for b.Loop() {
				NgramLookup(seq, 8, 24)
			}
		})
	}
}
